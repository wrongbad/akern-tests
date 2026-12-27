"""The conversation, the calls and the jobs, whatever the provider."""

import json
import os
import pty
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import AKERN, Akern, environment, until


# ---- talking

def test_message_while_talking(akern, model):
    """It waits for the reply to end; it does not stop it."""
    agent = akern()
    agent.type("one")
    turn = model.turn()
    turn.text("thinking ")
    agent.shows("thinking")
    agent.type("two")
    model.quiet(0.5)
    assert not turn.hung_up
    turn.say("done")
    turn = model.turn()
    assert turn.chat == [("user", "one"), ("assistant", "thinking done"), ("user", "two")]
    turn.say("ok")
    assert agent.ends() == 0


def test_bad_lines(akern, model):
    agent = akern()
    agent.type("{not json", {"type": "send"}, {"type": "send", "content": []}, {"no": "type"}, "", "hi")
    turn = model.turn()
    assert turn.chat == [("user", "hi")]
    turn.say("ok")
    assert agent.ends() == 0
    assert agent.out.count("error") >= 3


def test_a_slash_is_nothing_special(akern, model):
    agent = akern()
    agent.type("/model is what?")
    assert model.turn().chat == [("user", "/model is what?")]


def test_line_editing(model, session, tmp_path):
    """At a terminal: left arrow edits the line; up brings back the last, of an earlier run too."""
    env = environment(model, tmp_path, TERM="xterm")

    def terminal():
        pid, fd = pty.fork()
        if not pid:
            os.chdir(tmp_path)
            os.execvpe(AKERN[0], [*AKERN, str(session)], env)
        time.sleep(1.5)
        return pid, fd

    def close(pid, fd):
        os.write(fd, b"\x04")  # Ctrl-D
        until(lambda: os.waitpid(pid, os.WNOHANG)[0], 5, "Ctrl-D does not end it")
        os.close(fd)

    pid, fd = terminal()
    os.write(fd, b"helo\x1b[Dl\r")
    turn = model.turn(5)
    assert turn.heard == "hello"
    turn.say("ok")
    time.sleep(1)
    close(pid, fd)
    pid, fd = terminal()
    os.write(fd, b"\x1b[A!\r")
    turn = model.turn(5)
    assert turn.heard == "hello!"
    turn.say("ok")
    time.sleep(1)
    close(pid, fd)


def test_help(tmp_path):
    out = subprocess.run([*AKERN, "--help"], cwd=tmp_path, capture_output=True, text=True, timeout=5, stdin=subprocess.DEVNULL)
    assert out.returncode == 0 and not list(tmp_path.iterdir())
    for name in "AKERN_BASE_URL", "AKERN_MODEL", "AKERN_EFFORT", "AKERN_SHELL":
        assert name in out.stdout


# ---- calls

def test_calls_at_once(akern, model):
    agent = akern()
    agent.type("go")
    # each waits for the other
    pair = "touch {0}; until [ -e {1} ]; do sleep 0.05; done"
    model.turn().call(pair.format("a", "b"), pair.format("b", "a"))
    model.turn(5).say("ok")
    assert agent.ends() == 0


def test_bad_calls(akern, model):
    agent = akern()
    agent.type("go")
    [id] = model.turn().call({})
    turn = model.turn()
    assert turn.results[id] == "[not run]\nno command given\n"
    [id] = turn.call("ls", name="nosuch")
    turn = model.turn()
    assert turn.results[id] == "[not run]\nno tool named nosuch\n"
    turn.say("ok")
    assert agent.ends() == 0


def test_no_terminal(model, session, tmp_path):
    """A command that asks for a password at akern's terminal fails; it does not wait for good."""
    env = environment(model, tmp_path)
    pid, fd = pty.fork()
    if not pid:
        os.chdir(tmp_path)
        os.execvpe(AKERN[0], [*AKERN, str(session)], env)
    try:
        time.sleep(1.5)
        os.write(fd, b"go\r")
        [id] = model.turn(5).call("read -r password </dev/tty && echo typed")
        assert model.turn(5).results[id].startswith("[exit 1]")
    finally:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        os.close(fd)


def test_odd_calls(akern, model):
    """Whatever a model asks for, it gets an answer, and can go on."""
    agent = akern()
    agent.type("go")
    ids = model.turn().call({"command": "echo a", "wait": "5"}, {"command": "echo b", "wait": [1]}, {"command": ["ls"]})
    turn = model.turn()
    assert list(turn.results) == ids
    turn.say("ok")
    agent.eof()
    model.settle()  # one may have gone on as a job
    assert agent.exits() == 0


def test_one_tool(akern, model):
    agent = akern()
    agent.type("go")
    [(name, (_, schema))] = model.turn().tools.items()
    assert name == "shell" and set(schema["properties"]) == {"command", "wait"}


def test_shell(akern, model, tmp_path):
    """AKERN_SHELL runs the commands, and the model is told which it is."""
    shell = tmp_path / "mysh"
    shell.write_text('#!/bin/sh\necho "mysh: $2"\n')
    shell.chmod(0o755)
    agent = akern(AKERN_SHELL=str(shell))
    agent.type("go")
    turn = model.turn()
    assert "mysh" in turn.tools["shell"][0]
    [id] = turn.call("some words")
    assert model.turn().results[id] == "[exit 0]\nmysh: some words\n"


def test_calls_have_the_settings(akern, model):
    """So an akern that one starts is like this one."""
    agent = akern(AKERN_EFFORT="low")
    agent.type("go")
    [id] = model.turn().call("echo $AKERN_MODEL $AKERN_EFFORT $AKERN_SHELL")
    assert model.turn().results[id] == f"[exit 0]\n{model.env['AKERN_MODEL']} low bash\n"


# ---- jobs

def job_details(session, turn, call):
    """Check the notice against the actual command, independent of its wording."""
    events = (json.loads(line) for line in session.read_text().split("\n") if line)
    pid = next(e["pid"] for e in events if e["type"] == "tool_start" and e["call"] == call)
    output = Path(f"{session}.d/calls/{call}.out")
    note = turn.results[call]
    assert output.is_file() and str(output) in note
    assert re.search(rf"(?<!\d){pid}(?!\d)", note.replace(str(output), ""))
    return output, pid


def test_job(akern, model, session):
    agent = akern()
    agent.type("go")
    [id] = model.turn().call({"command": "sleep 1.5; echo late", "wait": 0})
    turn = model.turn(1.4)
    job_details(session, turn, id)
    turn.say("waiting")
    agent.eof()
    turn = model.turn()
    assert id in turn.heard and turn.heard.endswith("[exit 0]\nlate\n"), "its result wakes the model, after eof too"
    turn.say("ok")
    assert agent.exits() == 0


def test_deadline_only_closes_its_own_call(akern, model, session, tmp_path):
    agent = akern()
    agent.type("go")
    slow, other = model.turn().call(
        {"command": "until test -e release; do sleep .05; done; echo late", "wait": 0},
        "until test -e ready; do sleep .05; done; echo first",
    )
    until(lambda: any(json.loads(line)["type"] == "job" for line in session.read_text().splitlines()))
    (tmp_path / "ready").touch()
    turn = model.turn()
    assert list(turn.results) == [slow, other]
    job_details(session, turn, slow)
    assert turn.results[other] == "[exit 0]\nfirst\n"
    (tmp_path / "release").touch()
    turn.say("ok")
    turn = model.turn()
    assert slow in turn.heard and turn.heard.endswith("late\n")
    turn.say("done")
    assert agent.ends() == 0


def test_job_output_file(akern, model, session):
    """The note says where its output goes, to look at meanwhile."""
    agent = akern()
    agent.type("go")
    [id] = model.turn().call({"command": "echo early; sleep 3", "wait": 0.5})
    turn = model.turn()
    path, _ = job_details(session, turn, id)
    [id] = turn.call(f"cat {shlex.quote(str(path))}")
    assert model.turn().results[id] == "[exit 0]\nearly\n"


def test_message_makes_jobs(akern, model, session):
    """A message never waits for a call: what still runs goes on as a job."""
    agent = akern()
    agent.type("go")
    slow, fast = model.turn().call("sleep 2; echo slow", "echo fast")
    time.sleep(0.6)
    t0 = time.monotonic()
    agent.type("how is it going?")
    turn = model.turn()
    assert time.monotonic() - t0 < 1, "the message waited"
    job_details(session, turn, slow)
    assert turn.results[fast] == "[exit 0]\nfast\n"
    assert turn.heard == "how is it going?"
    turn.say("fine")
    turn = model.turn()
    assert slow in turn.heard and turn.heard.endswith("[exit 0]\nslow\n")
    turn.say("ok")
    assert agent.ends() == 0


def test_stop_a_job(akern, model, session, nap):
    """Its note gives its process group, so the model can stop all of it, with a
    command like any other."""
    agent = akern()
    agent.type("go")
    [id] = model.turn().call({"command": f"({nap.command} & wait) & wait", "wait": 0})
    turn = model.turn()
    until(lambda: nap.runs, why="the job did not start")
    _, pid = job_details(session, turn, id)
    turn.call(f"kill -- -{pid}")
    until(lambda: not nap.runs, 5, "it still runs")
    heard = model.settle()
    assert id in heard and "[exit 143]" in heard
    assert agent.ends() == 0


# ---- abort

def test_abort(akern, model, nap):
    agent = akern()
    agent.type("go")
    [id] = model.turn().call(f"{nap.command} & wait")
    until(lambda: nap.runs)
    agent.type({"type": "abort"})
    until(lambda: not nap.runs, 5, "it still runs")
    model.quiet()
    agent.type("hi")
    turn = model.turn()
    assert turn.results[id].startswith("[killed]") and turn.heard == "hi"
    turn.say("ok")
    assert agent.ends() == 0


def test_abort_while_talking(akern, model):
    agent = akern()
    agent.type("go")
    turn = model.turn()
    turn.text("so ")
    agent.shows("so ")
    agent.type("later", {"type": "abort"})
    until(lambda: turn.hung_up, 3, "it still listens")
    turn.done.set()
    model.quiet()
    agent.type("hi")
    turn = model.turn()
    assert ("user", "hi") in turn.chat and "later" not in str(turn.chat), "what waited was sent anyway"
    turn.say("ok")
    assert agent.ends() == 0


def test_abort_leaves_jobs(akern, model, nap):
    agent = akern()
    agent.type("go")
    model.turn().call({"command": f"{nap.command} & wait", "wait": 0})
    model.turn().say("waiting")
    until(lambda: nap.runs)
    agent.type({"type": "abort"})
    time.sleep(0.5)
    assert nap.runs
    agent.type({"type": "abort", "jobs": True})
    until(lambda: not nap.runs, 5, "it still runs")
    model.quiet()
    assert agent.ends() == 0


def test_exit_with_job(akern, model, nap):
    """Exiting while idle stops remaining jobs without starting another run."""
    agent = akern()
    agent.type("go")
    model.turn().call({"command": nap.command, "wait": 0})
    model.turn().say("waiting")
    agent.shows("waiting")
    until(lambda: nap.runs)
    agent.type({"type": "exit"})
    assert agent.exits() == 0
    until(lambda: not nap.runs)
    assert "Traceback" not in agent.out
    model.quiet(0.2)


def test_abort_is_thorough(akern, model, nap):
    """A child deaf to SIGTERM goes too."""
    agent = akern()
    agent.type("go")
    model.turn().call(f"bash -c \"trap '' TERM; {nap.command} & wait; wait\"")
    until(lambda: nap.runs)
    agent.type({"type": "abort"})
    until(lambda: not nap.runs, 6, "it still runs")


# ---- signals

SIGNALS = [signal.SIGINT, signal.SIGHUP, signal.SIGTERM]


@pytest.mark.parametrize("sig", SIGNALS)
def test_signal(akern, model, nap, sig):
    """It ends, and so do its calls and its jobs; the session goes on."""
    job = type(nap)()
    agent = akern()
    agent.type("go")
    first, id = model.turn().call({"command": job.command, "wait": 0}, nap.command)
    until(lambda: nap.runs and job.runs)
    t0 = time.monotonic()
    agent.signal(sig)
    assert agent.exits(5) != 0
    until(lambda: not nap.runs and not job.runs, 3, "a call still runs")
    assert time.monotonic() - t0 < 3
    agent = akern()
    agent.type("hi")
    turn = model.turn()
    assert turn.results[id].startswith("[interrupted") and turn.heard == "hi"
    turn.say("ok")
    assert agent.ends() == 0


@pytest.mark.parametrize("sig", SIGNALS)
def test_signal_status(akern, sig):
    agent = akern()
    agent.shows("session")
    agent.signal(sig)
    code = agent.exits(5)
    assert (128 - code if code < 0 else code) == 128 + sig


# ---- the session's files

def test_new_session_is_named(akern, model):
    agent = akern(session=None)
    agent.shows("session /")
    path = agent.out.split("session ", 1)[1].split("\n")[0]
    agent.type("hi")
    model.turn().say("Hello")
    assert agent.ends() == 0
    agent = akern(path)
    agent.type("again")
    assert model.turn().chat == [("user", "hi"), ("assistant", "Hello"), ("user", "again")]


def test_resume_odd_characters(akern, model):
    odd = "a\u2028b\u0085c\u2029d ✓"
    agent = akern()
    agent.type(odd)
    model.turn().say("Hello")
    assert agent.ends() == 0
    agent = akern()
    agent.type("again")
    assert model.turn().chat[0] == ("user", odd)


def test_session_is_every_event(akern, model, session):
    agent = akern()
    agent.type("hi")
    [id] = model.turn().call("echo out")
    model.turn().say("Hello", tokens=1234)
    assert agent.ends() == 0
    lines = session.read_text().split("\n")
    assert lines.pop() == "" and all(line.startswith('{"type":"') for line in lines)
    events = [json.loads(line) for line in lines]
    kinds = [e["type"] for e in events]
    assert [k for k in kinds if k in ("send", "run_start", "message", "tool_start", "block", "run_end", "exit")] == [
        "send", "run_start", "message", "message", "tool_start", "block", "message", "message", "run_end", "exit"]
    said = [e["message"] for e in events if e["type"] == "message"]
    assert [m["type"] for m in said] == ["message", "function_call", "function_call_output", "message"]
    assert said[0]["role"] == "user" and said[0]["content"] == [{"type": "input_text", "text": "hi"}]
    assert said[1]["call_id"] == said[2]["call_id"] == id and said[1]["name"] == "shell"
    assert json.loads(said[1]["arguments"]) == {"command": "echo out"}
    assert said[3]["role"] == "assistant"
    assert [e for e in events if e["type"] == "turn_end"][-1]["usage"]["input"] == 1234
    assert [e["reason"] for e in events if e["type"] == "run_end"] == ["done"]


def test_session_has_the_system_prompt(akern, model, session, tmp_path):
    """As the model is sent it; made afresh each time akern starts."""
    for note in "Use tabs.", "Use spaces.":
        (tmp_path / "AGENTS.md").write_text(note)
        agent = akern()
        agent.type("hi")
        turn = model.turn()
        assert note in turn.system
        turn.say("ok")
        assert agent.ends() == 0
        events = [json.loads(line) for line in session.read_text().splitlines()]
        assert [e["content"].strip() for e in events if e["type"] == "system"][-1] == turn.system.strip()
    assert [e["type"] for e in events].count("system") == 2


def test_session_from_another_akern(akern, model, session):
    """One goes on from its messages; what it does not know, it leaves."""
    session.write_text("".join(json.dumps(event) + "\n" for event in [
        {"type": "something_new", "x": 1},
        {"type": "message", "source": "inbox", "run": 1, "message": {
            "role": "user", "content": [{"type": "text", "text": "hi"}]}},
        {"type": "message", "source": "assistant", "run": 1, "turn": 1, "message": {
            "role": "assistant", "content": [{"type": "text", "text": "Hello"}]}},
    ]) + '{"type":"mess')
    agent = akern()
    agent.type("again")
    turn = model.turn()
    assert turn.chat == [("user", "hi"), ("assistant", "Hello"), ("user", "again")]
    turn.say("ok")
    assert agent.ends() == 0


def test_context_from_another_akern(akern, model, session):
    """What came before the last turn_start is in the context file; what came after is not."""
    def message(role, text):
        return {"role": role, "content": [{"type": "text", "text": text}]}
    session.write_text("".join(json.dumps(event) + "\n" for event in [
        {"type": "message", "source": "inbox", "run": 1, "message": message("user", "hi")},
        {"type": "turn_start", "run": 1, "turn": 1},
        {"type": "message", "source": "assistant", "run": 1, "turn": 1, "message": message("assistant", "Hello")},
        {"type": "turn_end", "run": 1, "turn": 1, "stop": "end_turn"},
    ]))
    Path(f"{session}.d").mkdir()
    Path(f"{session}.d/context.jsonl").write_text(json.dumps(message("user", "pruned")) + "\n")
    agent = akern()
    agent.type("again")
    turn = model.turn()
    assert turn.chat == [("user", "pruned"), ("assistant", "Hello"), ("user", "again")]
    turn.say("ok")
    assert agent.ends() == 0


# ---- failures

def test_failed_run_exits_1(akern, model):
    agent = akern()
    agent.type("hi")
    model.turn().error(401, "Incorrect API key")
    agent.shows("Incorrect API key")
    assert agent.ends() == 1
    agent = akern()
    agent.type("again")
    model.turn().say("ok")
    assert agent.ends() == 0, "that was another run"


def test_no_such_provider(akern):
    agent = akern(AKERN_MODEL="nosuch/model")
    agent.type("hi")
    agent.shows("nosuch")
    agent.shows("error")
    assert agent.ends() == 1


# ---- the model's context

def edit(path, code):
    return shlex.join([sys.executable, "-c", f"import json,sys\np=sys.argv[1]\n{code}", path])


def test_context_written_by_hand(akern, model):
    """One message, its content a plain string, no newline at the end."""
    agent = akern()
    agent.type("secret")
    model.turn().say("ok")
    agent.type("go")
    turn = model.turn()
    turn.call(edit(turn.context, "open(p,'w').write(json.dumps(dict(role='user', content='a summary')))"))
    turn = model.turn()
    assert turn.chat[0] == ("user", "a summary") and "secret" not in str(turn.chat)


def test_context_edit_while_steered(akern, model):
    """A message that comes during an edit reaches the model."""
    agent = akern()
    agent.type("first")
    model.turn().say("ok")
    agent.type("go")
    turn = model.turn()
    turn.call(edit(turn.context, "import time; s=open(p).read(); time.sleep(1); open(p,'w').write(s)"))
    time.sleep(0.5)
    agent.type("steer")
    turn = model.turn()
    assert turn.heard == "steer"
    turn.say("ok")


def test_context_not_json(akern, model):
    agent = akern()
    agent.type("one")
    model.turn().say("ok")
    agent.type("two")
    turn = model.turn()
    turn.call(edit(turn.context, "open(p,'a').write('{oops'+chr(10))"))
    turn = model.turn()
    assert turn.chat[:-1] == [("user", "one"), ("assistant", "ok"), ("user", "two")]
    assert "{oops" in went_back(turn, "")
    turn.say("ok")
    assert agent.ends() == 0


def went_back(turn, reason) -> str:
    """The one thing the model is told when its turn failed; returns what failed."""
    assert turn.heard.startswith("[your next turn failed: ") and reason in turn.heard
    assert turn.heard.count("your next turn failed") == 1, "it is told once"
    return Path(re.search(r"/\S+context\.jsonl\.failed", turn.heard)[0]).read_text()


def test_failed_turn_goes_back(akern, model):
    """To the context after the last turn that did not fail, as it was: nothing of what
    failed is in it, not even made short. The model is told why, and where that is."""
    agent = akern()
    agent.type("one")
    model.turn().say("ok")
    agent.type("two")
    [id] = model.turn().call("seq 20000")
    model.turn().error(400, "maximum context length exceeded")
    turn = model.turn()
    assert turn.chat[:-1] == [("user", "one"), ("assistant", "ok"), ("user", "two")]
    assert turn.results == {id: "[interrupted: its result is not here]"}
    assert "19999" in went_back(turn, "maximum context length exceeded")
    turn.say("ok")
    assert agent.ends() == 0


def test_any_failure_goes_back(akern, model):
    """Whatever the reason. What was typed is with what failed."""
    agent = akern()
    agent.type("one")
    model.turn().say("ok")
    agent.type("two")
    model.turn().error(401, "Incorrect API key")
    turn = model.turn()
    assert turn.chat[:-1] == [("user", "one"), ("assistant", "ok")]
    assert "two" in went_back(turn, "Incorrect API key")
    turn.say("ok")
    assert agent.ends() == 0


def test_goes_back_once(akern, model):
    """A second failure in a row ends the run; after a turn that does not fail, it can again."""
    agent = akern()
    agent.type("one")
    model.turn().say("ok")
    agent.type("two")
    model.turn().error(401, "Incorrect API key")
    model.turn().error(401, "Incorrect API key")
    model.quiet(1)
    agent.type("three")
    turn = model.turn()
    assert turn.chat[:2] == [("user", "one"), ("assistant", "ok")] and turn.heard.endswith("]\nthree")
    turn.say("better")
    agent.type("four")
    model.turn().error(400, "no")
    turn = model.turn()
    assert ("user", "three") in turn.chat and "four" in went_back(turn, "no")
    turn.error(400, "no")
    assert agent.ends() == 1


def test_goes_back_when_resumed(akern, model):
    agent = akern()
    agent.type("one")
    model.turn().say("ok")
    assert agent.ends() == 0
    agent = akern()
    agent.type("two")
    model.turn().error(400, "no")
    turn = model.turn()
    assert turn.chat[:-1] == [("user", "one"), ("assistant", "ok")] and "two" in went_back(turn, "no")
    turn.say("ok")
    assert agent.ends() == 0


def test_result_edited_away(akern, model):
    """An edit that a provider refuses is a turn that fails, like any other."""
    agent = akern()
    agent.type("go")
    [first] = model.turn().call("echo out")
    turn = model.turn()
    [second] = turn.call(edit(turn.context, "L=open(p).readlines(); del L[2]; open(p,'w').writelines(L)"))
    turn = model.turn()
    assert model.refused.pop(), "the server refuses it"
    went_back(turn, first)
    assert turn.results[first] == "[exit 0]\nout\n" and turn.results[second].startswith("[interrupted")
    turn.say("ok")
    assert agent.ends() == 0


def test_killed_in_a_call(akern, model):
    """Resumed, it does not go on by itself; its calls are answered, and stay so."""
    agent = akern()
    agent.type("go")
    ids = model.turn().call("sleep 5", "sleep 6")
    time.sleep(0.5)
    agent.signal(signal.SIGKILL)
    agent.exits()
    for text in "hi", "again":
        agent = akern()
        model.quiet(1)
        agent.type(text)
        turn = model.turn()
        assert turn.heard == text and turn.results == dict.fromkeys(ids, "[interrupted: its result is not here]")
        turn.say("ok")
        assert agent.ends() == 0


def test_meter(akern, model):
    """The last result says how full the context is."""
    agent = akern()
    agent.type("go")
    a, b = model.turn().call("echo a", "echo b", tokens=1234)
    turn = model.turn()
    assert turn.results[a] == "[exit 0]\na\n"
    assert turn.results[b].endswith("\n[context: 1234 tokens]")
    assert "context:" not in agent.out, "it is not done"


def test_meter_in_a_chat(akern, model):
    """After each reply, when resumed too: the model is to prune in time. The screen says it as well."""
    agent = akern()
    agent.type("hi")
    turn = model.turn()
    assert turn.heard == "hi"
    turn.say("Hello", tokens=1234)
    agent.shows("Hello\ncontext: 1234 tokens\n")
    agent.type("again")
    turn = model.turn()
    assert turn.heard == "[context: 1234 tokens]\nagain"
    turn.say("ok", tokens=1300)
    assert agent.ends() == 0
    agent = akern()
    agent.type("more")
    turn = model.turn()
    assert turn.heard == "[context: 1300 tokens]\nmore"
    turn.say("ok")
    assert agent.ends() == 0


# ---- what a command prints

def test_long_output_is_whole(akern, model):
    agent = akern()
    agent.type("go")
    [id] = model.turn().call("seq 30000")
    assert model.turn().results[id] == "[exit 0]\n" + "".join(f"{n}\n" for n in range(1, 30001))


def test_screen_shows_both_ends(akern, model):
    """All of a short output; of each end of a long one, 3 lines or 200 characters,
    whichever is less, and the file that has it all."""
    agent = akern()
    agent.type("go")
    model.turn().call("seq 11 16")
    model.turn().call("printf %0600d 0; printf %0600d 0 | tr 0 1; echo; printf %0600d 0 | tr 0 2")
    model.turn().call("seq 101 109")
    model.turn().say("ok")
    assert agent.ends() == 0
    assert "output " + "\n       ".join("11 12 13 14 15 16".split()) + "\n" in agent.out
    file = re.search("output 101\n +102\n +103\n\\.\\.\\. 13 more characters in (.*)\n +107\n +108\n +109\n", agent.out)[1]
    assert Path(file).is_absolute() and Path(file).read_text().split() == [str(n) for n in range(101, 110)]
    assert re.search("output 0{200}\n\\.\\.\\. 1401 more characters in .*\n +2{200}\n", agent.out)


def test_binary(akern, model, tmp_path):
    (tmp_path / "x").write_bytes(b"\x7fELF\0\0\xff\xfe" * 50)
    agent = akern()
    agent.type("look")
    [id] = model.turn().call("cat x")
    result = model.turn().results[id]
    assert "ELF" not in result and "400 bytes" in result


def test_huge_output(akern, model):
    """More than any context holds is not sent, nor read; the model is told where it is."""
    agent = akern()
    agent.type("go")
    [id] = model.turn().call("head -c 20000000 /dev/zero | tr '\\0' a")
    result = model.turn().results[id]
    assert len(result) < 1000 and "20000000 bytes" in result
    assert Path(re.search("It is in (.*)]", result)[1]).stat().st_size == 20000000


def test_stray_byte_is_text(akern, model):
    agent = akern()
    agent.type("look")
    [id] = model.turn().call(r"printf 'by Jos\351, and others\n'")
    assert model.turn().results[id] == "[exit 0]\nby Jos\ufffd, and others\n"


# ---- where it works

def test_project_notes(akern, model, tmp_path):
    """AGENTS.md, or CLAUDE.md, from the repository's root down to here."""
    here = tmp_path / "repo" / "sub"
    here.mkdir(parents=True)
    (tmp_path / "AGENTS.md").write_text("Outside.\n")
    (tmp_path / "repo" / ".git").mkdir()
    (tmp_path / "repo" / "CLAUDE.md").write_text("Always use tabs.\n")
    (here / "AGENTS.md").write_text("Never use tabs.\n")
    agent = Akern(here, environment(model, tmp_path), [])
    try:
        agent.type("hi")
        system = model.turn().system
    finally:
        agent.stop()
    assert str(here) in system and "Outside." not in system
    assert 0 < system.index("Always use tabs.") < system.index("Never use tabs.")


def test_subagent(akern, model):
    """An akern is a command like any other; what it says is its result."""
    agent = akern()
    agent.type("go")
    [id] = model.turn().call(f"echo 'your task' | {shlex.join(AKERN)}")
    turn = model.turn()
    assert turn.chat == [("user", "your task")], "it knows only its task"
    turn.say("task done")
    turn = model.turn()
    assert turn.results[id].startswith("[exit 0]\n") and "task done" in turn.results[id]
    turn.say("ok")
    assert agent.ends() == 0


def test_prompt_says_how_to_run_a_subagent(akern, model):
    """And how to go on with one."""
    akern().type("go")
    turn = model.turn()
    [start, more] = re.findall(r"`(echo .+?)`", turn.system)
    [id] = turn.call(start)
    turn = model.turn()
    assert turn.chat == [("user", "a task")]
    turn.say("done")
    turn = model.turn()
    path = re.search(r"session (.+)", turn.results[id])[1]
    turn.call(more.replace("SESSION", path))
    assert model.turn().chat == [("user", "a task"), ("assistant", "done"), ("user", "more")]


def test_prompt_names_the_readme(akern, model):
    """Where the model reads how to change what it runs in."""
    akern().type("go")
    readme = re.search(r"Agent harness: (.+)", model.turn().system)[1]
    assert Path(readme).is_absolute() and Path(readme).read_text().startswith("# akern")
