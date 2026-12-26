"""The model, played by the test: a server on 127.0.0.1 that speaks OpenAI's
Chat Completions and Anthropic's Messages, and answers each request as the test
says, piece by piece.

A request is a Turn, which reads the same whichever API it came by. The server
turns down what the real ones do: a call without its result, and thinking that
is not where it was thought.
"""

import hashlib
import json
import os
import queue
import re
import select
import socket
import threading
from collections import namedtuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WAIT = 15  # seconds for what should happen
MCP = "mcp__akern__"  # what Claude Code puts before the name of akern's tools

Said = namedtuple("Said", "role text calls results images")  # one message: calls and results by id


class Turn:
    """One request, waiting for its answer."""

    def __init__(self, handler, body):
        self.handler, self.body, self.started = handler, body, False
        self.done = threading.Event()
        self.headers = handler.headers

    # ---- what the model is sent: a subclass has system, tools, effort, and
    # messages, each a Said

    @property
    def model(self) -> str:
        return self.body["model"]

    @property
    def chat(self) -> list[tuple[str, str]]:
        """Who said what: (role, text), without the calls and their results."""
        return [(m.role, m.text) for m in self.messages if m.text]

    @property
    def results(self) -> dict[str, str]:
        return {id: text for m in self.messages for id, text in m.results.items()}

    @property
    def images(self) -> list[str]:
        """Each image, as a data: URL."""
        return [url for m in self.messages for url in m.images]

    @property
    def heard(self) -> str:
        """The text that is new since the model last spoke."""
        new = []
        for m in self.messages:
            new = [] if m.role == "assistant" else new + [m.text] if m.text else new
        return "\n".join(new)

    @property
    def context(self) -> str:
        """The file the prompt says the context is in."""
        return re.search(r"\S+/context\.jsonl", self.system)[0]

    # ---- what it answers: a subclass has think, text, end and call

    def say(self, text: str, tokens=0) -> None:
        self.text(text)
        self.end(tokens=tokens)

    def send(self, line: str) -> None:
        """A line of the stream, as it is."""
        h = self.handler
        if not self.started:
            self.started = True
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Connection", "close")
            h.end_headers()
        h.wfile.write(line.encode())
        h.wfile.flush()

    def error(self, status: int, message: str, type="error") -> None:
        data = json.dumps({"type": "error", "error": {"type": type, "message": message}}).encode()
        h = self.handler
        h.send_response(status)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(data)))
        h.send_header("Connection", "close")
        h.end_headers()
        h.wfile.write(data)
        self.done.set()

    def overloaded(self) -> None:
        """An error in the stream, before it has said anything."""
        self.data({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
        self.done.set()

    @property
    def hung_up(self) -> bool:
        """The agent has closed the connection: it no longer listens."""
        sock = self.handler.connection
        try:
            return bool(select.select([sock], [], [], 0)[0]) and sock.recv(1, socket.MSG_PEEK) == b""
        except (OSError, ValueError):
            return True


def inputs(commands, ids):
    """Each call, its id and its whole input: a command alone, or all of it."""
    ids = ids or [f"call_{os.urandom(4).hex()}" for _ in commands]
    return [(id, {"command": c} if isinstance(c, str) else c) for id, c in zip(ids, commands)]


class Completions(Turn):
    """OpenAI's Chat Completions."""

    @property
    def key(self):
        return self.headers.get("Authorization", "").removeprefix("Bearer ")

    @property
    def effort(self):
        return self.body.get("reasoning_effort")

    @property
    def system(self):
        return "\n".join(m["content"] for m in self.body["messages"] if m["role"] == "system")

    @property
    def tools(self):
        return {t["function"]["name"]: (t["function"]["description"], t["function"]["parameters"])
                for t in self.body["tools"]}

    @property
    def messages(self):
        out = []
        for m in self.body["messages"]:
            parts = m.get("content") or []
            parts = [{"type": "text", "text": parts}] if isinstance(parts, str) else parts
            text = "\n".join(p["text"] for p in parts if p["type"] == "text")
            if m["role"] == "tool":
                out.append(Said("user", "", {}, {m["tool_call_id"]: text}, []))
            elif m["role"] != "system":
                calls = {c["id"]: json.loads(c["function"]["arguments"]) for c in m.get("tool_calls") or []}
                out.append(Said(m["role"], text, calls, {}, [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]))
        return out

    def wrong(self):
        waiting = set()
        for m in self.body["messages"]:
            if m["role"] == "tool":
                if m["tool_call_id"] not in waiting:
                    return "a 'tool' message must answer a call in the assistant message before it"
                waiting.remove(m["tool_call_id"])
            elif waiting:
                return f"tool_call_ids without a response: {waiting}"
            else:
                waiting = {c["id"] for c in m.get("tool_calls") or []}
        return waiting and f"tool_call_ids without a response: {waiting}"

    def data(self, data):
        self.send(f"data: {json.dumps(data)}\n\n")

    def delta(self, finish=None, **delta):
        self.data({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    def think(self, text, field="reasoning_content"):
        self.delta(**{field: text})

    def text(self, text):
        self.delta(content=text)

    def end(self, reason="stop", tokens=0):
        self.delta(finish=reason)
        if tokens:
            self.data({"choices": [], "usage": {"prompt_tokens": tokens, "completion_tokens": 0}})
        self.send("data: [DONE]\n\n")
        self.done.set()

    def call(self, *commands, tokens=0, name="shell", ids=None):
        """Asks for these calls; returns their ids."""
        calls = inputs(commands, ids)
        for n, (id, input) in enumerate(calls):
            args = json.dumps(input)
            self.delta(tool_calls=[{"index": n, "id": id, "type": "function",
                                    "function": {"name": name, "arguments": args[:5]}}])
            self.delta(tool_calls=[{"index": n, "function": {"arguments": args[5:]}}])
        self.end("tool_calls", tokens)
        return [id for id, _ in calls]


class Messages(Turn):
    """Anthropic's Messages: asked by akern, or by the claude it runs."""

    def __init__(self, handler, body):
        super().__init__(handler, body)
        self.opened = False
        self.blocks, self.last = 0, None  # how many there are, and the last one's type, while it is open
        self.prefix = MCP if any(t.get("name", "").startswith(MCP) for t in body.get("tools", [])) else ""

    @property
    def key(self):
        return self.headers.get("x-api-key") or self.headers.get("Authorization", "").removeprefix("Bearer ")

    @property
    def effort(self):
        return self.body.get("output_config", {}).get("effort")

    @property
    def system(self):
        return "\n".join(b["text"] for b in blocks(self.body.get("system")))

    @property
    def tools(self):
        return {t["name"].removeprefix(self.prefix): (t["description"], t["input_schema"]) for t in self.body["tools"]}

    @property
    def messages(self):
        out = []
        for m in self.body["messages"]:
            all = blocks(m["content"])
            results = {b["tool_use_id"]: blocks(b.get("content")) for b in all if b["type"] == "tool_result"}
            images = [b for b in [*(b for r in results.values() for b in r), *all] if b["type"] == "image"]
            out.append(Said(
                m["role"], "\n".join(b["text"] for b in all if b["type"] == "text"),
                {b["id"]: b["input"] for b in all if b["type"] == "tool_use"},
                {id: "\n".join(b["text"] for b in r if b["type"] == "text") for id, r in results.items()},
                [f"data:{b['source']['media_type']};base64,{b['source']['data']}" for b in images]))
        return out

    def wrong(self):
        waiting = set()
        for n, m in enumerate(self.body["messages"]):
            if more := m.keys() - {"role", "content"}:
                return f"messages.{n}.{min(more)}: Extra inputs are not permitted"
            have = {b["tool_use_id"] for b in blocks(m["content"]) if b["type"] == "tool_result"}
            if have != waiting:
                return f"messages.{n}: tool_use ids {waiting}, but tool_result blocks for {have}"
            waiting = {b["id"] for b in blocks(m["content"]) if b["type"] == "tool_use"}
        if waiting:
            return f"tool_use ids without tool_result blocks: {waiting}"
        binding = (self.body.get("thinking") or {}).get("block_binding")
        if binding and "thinking-binding-controls-2026-08-01" not in self.headers.get("anthropic-beta", ""):
            return "thinking.block_binding: Extra inputs are not permitted"
        if (binding or {}).get("prefix_mismatch_behavior") != "drop_block":
            for n, m in enumerate(self.body["messages"]):
                for b in blocks(m["content"]):
                    if b["type"] == "thinking" and b["signature"] != self.signature(n):
                        return (f"messages.{n}: Invalid `signature` in `thinking` block. "
                                "The block is bound to a different conversation.")

    def signature(self, n):
        """Of thinking in message n: all that came before it, as Claude read it."""
        before = [[m["role"], [{k: v for k, v in b.items() if k != "cache_control"}
                               for b in blocks(m["content"]) if b["type"] != "thinking"]]
                  for m in self.body["messages"][:n]]
        return hashlib.sha256(json.dumps([self.system, self.body.get("tools"), before], sort_keys=True).encode()).hexdigest()

    def data(self, data):
        if not self.opened:
            self.opened = True
            self.data({"type": "message_start", "message": {
                "id": f"msg_{id(self)}", "type": "message", "role": "assistant", "model": self.model, "content": [],
                "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}})
        self.send(f"event: {data['type']}\ndata: {json.dumps(data)}\n\n")

    def block(self, type, **start):
        """In a block of this type from here on: the one that is open, or a new one."""
        if type != self.last or type == "tool_use":
            self.close()
            self.data({"type": "content_block_start", "index": self.blocks, "content_block": {"type": type, **start}})
            self.last = type

    def close(self):
        if self.last:
            self.data({"type": "content_block_stop", "index": self.blocks})
            self.blocks, self.last = self.blocks + 1, None

    def delta(self, type, **delta):
        self.data({"type": "content_block_delta", "index": self.blocks, "delta": {"type": type, **delta}})

    def think(self, text):
        self.block("thinking", thinking="", signature="")
        self.delta("thinking_delta", thinking=text)
        self.delta("signature_delta", signature=self.signature(len(self.body["messages"])))

    def text(self, text):
        self.block("text", text="")
        self.delta("text_delta", text=text)

    def end(self, reason="end_turn", tokens=0):
        self.close()
        self.data({"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
                   "usage": {"input_tokens": tokens, "output_tokens": 0}})
        self.data({"type": "message_stop"})
        self.done.set()

    def call(self, *commands, tokens=0, name="shell", ids=None):
        calls = inputs(commands, ids)
        for id, input in calls:
            args = json.dumps(input)
            self.block("tool_use", id=id, name=self.prefix + name, input={})
            self.delta("input_json_delta", partial_json=args[:5])
            self.delta("input_json_delta", partial_json=args[5:])
        self.end("tool_use", tokens)
        return [id for id, _ in calls]


def blocks(content) -> list[dict]:
    return [{"type": "text", "text": content}] if isinstance(content, str) else content or []


class Model:
    def __init__(self, provider="openai"):
        self.provider = provider
        self.turns: queue.Queue[Turn] = queue.Queue()
        self.limit = None  # the tokens its context holds, if it is to say
        self.refused: list[str] = []  # why, for each request that a real server would not take
        model = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                """What the models hold: a list, as OpenRouter has it; or one, as Anthropic does."""
                self.close_connection = True
                one = {"id": "test-model", "type": "model", "display_name": "", "created_at": "2026-01-01T00:00:00Z"}
                every = {"data": [{"id": "other", "context_length": 1}, {**one, "context_length": model.limit}]}
                body = every if self.path.split("?")[0].endswith("/models") else {**one, "max_input_tokens": model.limit}
                self.send_response(200 if model.limit else 404)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def do_POST(self):
                self.close_connection = True
                kind = Messages if self.path.split("?")[0].endswith("/messages") else Completions
                try:
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                except ValueError:
                    return Turn(self, {}).error(400, "the body is not JSON")
                turn = kind(self, body)
                if wrong := turn.wrong():
                    model.refused.append(wrong)
                    return turn.error(400, wrong, "invalid_request_error")
                model.turns.put(turn)
                turn.done.wait(60)

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, *args):  # the agent hung up: that is its right
                pass

        self.server = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    @property
    def env(self) -> dict[str, str]:
        """What an akern needs to ask this one."""
        return {"AKERN_PROVIDER": self.provider, "AKERN_MODEL": "test-model",
                "OPENAI_BASE_URL": self.url + "/v1", "OPENAI_API_KEY": "sk-test",
                "ANTHROPIC_BASE_URL": self.url, "ANTHROPIC_API_KEY": "sk-test",
                "STANDIN_LIMIT": str(self.limit or "")}

    def turn(self, seconds=WAIT) -> Turn:
        """The next request."""
        try:
            return self.turns.get(timeout=seconds)
        except queue.Empty:
            raise AssertionError(f"the model was not asked anything within {seconds}s; refused: {self.refused}") from None

    def settle(self) -> str:
        """Answers "ok" until the model is not asked again; returns all it heard."""
        heard = ""
        while True:
            try:
                turn = self.turns.get(timeout=1)
            except queue.Empty:
                return heard
            heard += turn.heard + "\n"
            turn.say("ok")

    def quiet(self, seconds=1.0) -> None:
        """No request comes."""
        try:
            turn = self.turns.get(timeout=seconds)
        except queue.Empty:
            return
        raise AssertionError(f"the model was asked again: {turn.messages[-1]}")
