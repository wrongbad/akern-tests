"""What must be so whichever API the model is behind; then what is each one's own."""

import base64
import json
import os
import signal
import time

import pytest

from conftest import until
from test_kernel import edit

# a red dot
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC")

each = pytest.mark.parametrize("model", ["openai", "anthropic", "claude"], indirect=True)
apis = pytest.mark.parametrize("model", ["openai", "anthropic"], indirect=True)  # asked by akern itself
openai = pytest.mark.parametrize("model", ["openai"], indirect=True)
anthropic = pytest.mark.parametrize("model", ["anthropic"], indirect=True)
claude = pytest.mark.parametrize("model", ["claude"], indirect=True)


# ---- every provider

@each
def test_chat(akern, model):
    agent = akern()
    agent.type("hi")
    turn = model.turn()
    assert turn.model == "test-model" and turn.key == "sk-test" and turn.effort is None
    assert turn.system and turn.chat == [("user", "hi")]
    turn.say("Hello there")
    agent.shows("Hello there")
    agent.type("again")
    turn = model.turn()
    assert turn.chat == [("user", "hi"), ("assistant", "Hello there"), ("user", "again")]
    turn.say("Bye")
    agent.shows("Bye")
    assert agent.ends() == 0


@each
def test_streams(akern, model):
    agent = akern()
    agent.type("hi")
    turn = model.turn()
    turn.think("hmm")
    agent.shows("thinking", 3)
    turn.text("first ")
    agent.shows("first", 3)
    turn.say("second")
    agent.shows("first second")
    assert "hmm" not in agent.out


@each
def test_calls(akern, model):
    agent = akern()
    agent.type("go")
    turn = model.turn()
    turn.think("hmm")
    turn.text("Let me look.")
    a, b, c = turn.call("echo out; echo err >&2", "exit 3", "printf 'no newline'")
    turn = model.turn()
    assert ("assistant", "Let me look.") in turn.chat
    assert [list(m.calls) for m in turn.messages if m.calls] == [[a, b, c]]
    assert list(turn.results.items()) == [(a, "[exit 0]\nout\nerr\n"), (b, "[exit 3]\n"), (c, "[exit 0]\nno newline")]
    [d] = turn.call("echo more")
    turn = model.turn()
    assert list(turn.results) == [a, b, c, d]
    turn.say("ok")
    assert agent.ends() == 0


@each
def test_interrupt(akern, model):
    agent = akern()
    agent.type("one")
    turn = model.turn()
    turn.text("a long answer")
    agent.shows("a long answer")
    agent.type({"type": "send", "content": "stop", "when": "now"})
    until(lambda: turn.hung_up, 3, "it still listens")
    turn.done.set()
    turn = model.turn()
    assert turn.chat == [("user", "one"), ("assistant", "a long answer"), ("user", "stop")]
    turn.say("ok")
    assert agent.ends() == 0


@each
def test_steer(akern, model):
    """What is typed while calls run is heard with their results."""
    agent = akern()
    agent.type("go")
    [id] = model.turn().call("sleep 1.5; echo slow")
    time.sleep(0.5)
    agent.type("and also")
    turn = model.turn()
    assert turn.results[id].startswith("[a job now") and turn.heard == "and also"
    turn.say("sure")
    turn = model.turn()
    assert turn.heard == f"[the job {id} has ended] [exit 0]\nslow\n"
    turn.say("ok")
    assert agent.ends() == 0


@each
def test_image(akern, model, tmp_path):
    """It sees an image that a command prints, or a job."""
    (tmp_path / "dot.png").write_bytes(PNG)
    dot = "data:image/png;base64," + base64.b64encode(PNG).decode()
    agent = akern()
    agent.type("look")
    [id] = model.turn().call("cat dot.png")
    turn = model.turn()
    assert turn.results[id].startswith("[exit 0") and "image/png" in turn.results[id] and turn.images == [dot]
    turn.call({"command": "sleep 0.7; cat dot.png", "wait": 0})
    model.turn().say("waiting")
    turn = model.turn()
    assert turn.images == [dot, dot]
    turn.say("two dots")
    assert agent.ends() == 0


@each
def test_context_edit(akern, model):
    """What the model writes in its context is what it is sent from then on, its
    own thinking notwithstanding."""
    agent = akern()
    agent.type("secret")
    turn = model.turn()
    turn.think("hmm")
    turn.say("ok")
    agent.type("go")
    turn = model.turn()
    turn.think("prune it")
    [id] = turn.call(edit(turn.context, "s=open(p).read(); open(p,'w').write(s.replace('secret','pruned'))"))
    turn = model.turn()
    assert turn.chat == [("user", "pruned"), ("assistant", "ok"), ("user", "go")] and list(turn.results) == [id]
    turn.say("ok")
    assert agent.ends() == 0
    agent = akern()
    agent.type("hi")
    assert model.turn().chat[0] == ("user", "pruned")


@each
def test_context_rejected(akern, model):
    """A bad edit is undone, what came since stays, and the model hears why."""
    agent = akern()
    agent.type("one")
    model.turn().say("ok")
    agent.type("two")
    turn = model.turn()
    [id] = turn.call(edit(turn.context, "open(p,'w').write(json.dumps(dict(role='user', content='BAD'))+chr(10))"))
    model.turn().error(400, "BAD is not allowed", "invalid_request_error")
    turn = model.turn()
    assert turn.chat[:3] == [("user", "one"), ("assistant", "ok"), ("user", "two")] and list(turn.results) == [id]
    assert "BAD is not allowed" in turn.heard
    turn.say("ok")
    assert agent.ends() == 0


@each
def test_resume_with_other_settings(akern, model):
    """The environment says them, for each run of it."""
    agent = akern()
    agent.type("hi")
    turn = model.turn()
    turn.think("hmm")
    turn.call("echo out")
    model.turn().say("Hello")
    assert agent.ends() == 0
    agent = akern(AKERN_MODEL="other", AKERN_EFFORT="low")
    agent.type("again")
    turn = model.turn()
    assert turn.model == "other" and turn.effort == "low"
    assert turn.chat == [("user", "hi"), ("assistant", "Hello"), ("user", "again")] and len(turn.results) == 1
    turn.say("ok")
    assert agent.ends() == 0


def test_resume_with_another_provider(akern, model):
    agent = akern(AKERN_PROVIDER="anthropic")
    agent.type("hi")
    turn = model.turn()
    turn.think("hmm")
    turn.call("echo out")
    model.turn().say("Hello")
    assert agent.ends() == 0
    for provider in "openai", "claude", "anthropic":
        agent = akern(AKERN_PROVIDER=provider)
        agent.type(provider)
        turn = model.turn()
        assert turn.chat[:2] == [("user", "hi"), ("assistant", "Hello")] and turn.heard == provider
        turn.say("ok")
        assert agent.ends() == 0


@each
def test_error(akern, model):
    agent = akern()
    agent.type("hi")
    model.turn().error(401, "Incorrect API key", "authentication_error")
    agent.shows("Incorrect API key")
    model.quiet()
    assert agent.ends() == 1


@each
def test_cut_short(akern, model):
    """A reply that reaches its limit is not a run that goes on, and has no calls."""
    agent = akern()
    agent.type("hi")
    turn = model.turn()
    turn.text("so much to s")
    turn.end("max_tokens" if model.provider != "openai" else "length")
    agent.shows("max_tokens")
    model.quiet()
    agent.type("go on")
    turn = model.turn()
    assert turn.chat == [("user", "hi"), ("assistant", "so much to s"), ("user", "go on")]
    turn.say("ok")
    assert agent.ends() == 0


# ---- asked by akern itself: it is up to akern to try again

@apis
@pytest.mark.parametrize("status", [429, 503])
def test_busy(akern, model, status):
    agent = akern()
    agent.type("hi")
    model.turn().error(status, "busy")
    turn = model.turn(8)
    assert turn.chat == [("user", "hi")]
    turn.say("Hello")
    assert agent.ends() == 0
    assert "error" not in agent.out


@apis
def test_busy_in_the_stream(akern, model):
    """Before it has said anything, that is; after that, it is an error."""
    agent = akern()
    agent.type("hi")
    model.turn().overloaded()
    turn = model.turn(8)
    assert turn.chat == [("user", "hi")]
    turn.text("Hel")
    agent.shows("Hel")
    turn.overloaded()
    agent.shows("Overloaded")
    model.quiet(2)
    assert agent.ends() == 1


@apis
def test_stop_while_it_waits(akern, model):
    """Between tries it still listens."""
    agent = akern()
    agent.type("hi")
    model.turn().error(503, "busy")
    model.turn(8).error(503, "busy")
    agent.type({"type": "abort"})
    model.quiet(3)
    assert agent.ends() == 0


@openai
def test_no_server(akern, model):
    """One that is not there yet, as a local one may be, is tried again."""
    model.server.shutdown()
    model.server.server_close()
    agent = akern()
    agent.type("hi")
    time.sleep(1)
    assert "error" not in agent.out


# ---- each one's own

@openai
def test_stream_as_other_servers_write_it(akern, model):
    """\\r\\n; no space after data:; comments; calls with no index; "stop" with calls."""
    agent = akern()
    agent.type("hi")
    turn = model.turn()

    def chunk(delta, finish=None):
        turn.send("data:" + json.dumps({"choices": [{"delta": delta, "finish_reason": finish}]}) + "\r\n\r\n")
    turn.send(": keep-alive\r\n\r\n")
    chunk({"content": "Let me look."})
    chunk({"tool_calls": [{"id": "a", "function": {"name": "shell", "arguments": ""}}]})
    chunk({"tool_calls": [{"function": {"arguments": '{"command":'}}]})
    chunk({"tool_calls": [{"function": {"arguments": '"echo a"}'}}]})
    chunk({"tool_calls": [{"id": "b", "function": {"name": "shell", "arguments": '{"command":"echo b"}'}}]})
    chunk({}, "stop")
    turn.send("data:[DONE]\r\n\r\n")
    turn.done.set()
    turn = model.turn()
    assert turn.results == {"a": "[exit 0]\na\n", "b": "[exit 0]\nb\n"}


@anthropic
def test_messages_request(akern, model):
    """The prompt is cached; a refusal goes to another model; and the default is
    a model that is current."""
    agent = akern(AKERN_MODEL="")
    agent.type("hi")
    turn = model.turn()
    assert turn.model.startswith("claude-opus-")
    assert turn.body["cache_control"] == {"type": "ephemeral"}
    assert turn.body["thinking"]["type"] == "adaptive"
    assert turn.body["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in turn.headers["anthropic-beta"]


@anthropic
def test_thinking_is_sent_back(akern, model):
    agent = akern()
    agent.type("hi")
    turn = model.turn()
    turn.think("hmm")
    turn.call("echo out")
    [said] = [m for m in model.turn().body["messages"] if m["role"] == "assistant"]
    assert said["content"][0]["type"] == "thinking" and said["content"][0]["thinking"] == "hmm"
    assert said["content"][0]["signature"]


def claudes(tmp_path) -> int:
    """How many claudes have been started: the stand-in says."""
    log = tmp_path / "claudes"
    return len(log.read_text().splitlines()) if log.exists() else 0


@claude
def test_one_claude(akern, model, tmp_path):
    """One is kept between turns, so its prompt cache is; its thinking too. It
    ends with akern."""
    agent = akern(STANDIN_LOG=str(tmp_path / "claudes"))
    agent.type("hi")
    turn = model.turn()
    turn.think("hmm")
    turn.call("echo out")
    model.turn().say("Hello")
    agent.shows("Hello")
    agent.type("again")
    turn = model.turn()
    assert "hmm" in json.dumps(turn.body["messages"])
    turn.say("ok")
    agent.shows("ok")
    assert claudes(tmp_path) == 1
    [pid] = map(int, (tmp_path / "claudes").read_text().split())
    assert agent.ends() == 0
    until(lambda: gone(pid), 3, "claude still runs")


@claude
def test_claude_ends_when_akern_is_killed(akern, model, tmp_path):
    agent = akern(STANDIN_LOG=str(tmp_path / "claudes"))
    agent.type("hi")
    model.turn().call("sleep 5")
    [pid] = map(int, (tmp_path / "claudes").read_text().split())
    agent.signal(signal.SIGTERM)
    agent.exits(5)
    until(lambda: gone(pid), 3, "claude still runs")


@claude
def test_no_claude(akern, tmp_path):
    """It says what is missing."""
    (bin := tmp_path / "bin").mkdir()
    for dir in os.environ["PATH"].split(":"):
        for file in os.scandir(dir) if os.path.isdir(dir) else []:
            if file.name != "claude" and not (bin / file.name).exists():
                (bin / file.name).symlink_to(file.path)
    agent = akern(PATH=str(bin))
    agent.type("hi")
    agent.shows("claude is not on")
    assert agent.ends() == 1


def gone(pid) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False
