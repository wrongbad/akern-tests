"""akern's tests: strictly from outside, the same for every akern, whatever it is
written in.

A test plays both sides. It types, as a person does, and it is the model
(model.py), answering each request by hand. What it looks at is what anyone
could: the requests, stdout, the exit status, the session's files, and what
commands did to the world.
"""

import json
import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest

from model import WAIT, Model

HERE = Path(__file__).resolve().parent
if not os.environ.get("AKERN"):  # one on the PATH may not be the one you mean
    raise pytest.UsageError("AKERN is not set: the command to test, as in AKERN=path/to/akern")
AKERN = shlex.split(os.environ["AKERN"])
if "/" in AKERN[0]:
    AKERN[0] = str(Path(AKERN[0]).absolute())  # each test runs in a directory of its own


def pytest_report_header():
    return f"akern: {shlex.join(AKERN)}"


def until(condition, seconds=WAIT, why=""):
    """Waits for it; why says what is wrong, if it does not come: text, or what gives it."""
    deadline = time.monotonic() + seconds
    while not (value := condition()):
        assert time.monotonic() < deadline, f"not within {seconds}s: {why() if callable(why) else why}"
        time.sleep(0.02)
    return value


def environment(model, dir, **env) -> dict[str, str]:
    """What an akern runs in: nothing of ours that would steer it."""
    ours = {k: v for k, v in os.environ.items() if not k.startswith(("AKERN", "OPENAI", "ANTHROPIC"))}
    (dir / "tmp").mkdir(exist_ok=True)
    config = dir / "akern-proxy" / "config.toml"
    config.parent.mkdir(exist_ok=True)
    config.write_text(f"""
[connections.chat]
protocol = "chat"
base_url = "{model.url}/v1"
api_key = "sk-test"
key_url = "{model.url}/v1"
[connections.local]
protocol = "chat"
base_url = "{model.url}/v1"
auth = "none"
[connections.anthropic]
protocol = "anthropic"
base_url = "{model.url}"
key_url = "{model.url}"
api_key = "sk-test"
""")
    config.chmod(0o600)
    return {**ours, **model.env, "XDG_CONFIG_HOME": str(dir), "AKERN_SHELL": "bash", "NO_COLOR": "1", "TMPDIR": str(dir / "tmp"), **env}


class Akern:
    """One run of it, and the person at its keyboard."""

    def __init__(self, dir, env, args):
        self.out = ""
        self.process = subprocess.Popen(
            [*AKERN, *args], cwd=dir, env=env, start_new_session=True, text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))  # ignored, if we run in the background
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        while chunk := os.read(self.process.stdout.fileno(), 65536):
            self.out += chunk.decode(errors="replace")

    def type(self, *lines) -> None:
        """Lines, or commands."""
        for line in lines:
            self.process.stdin.write((line if isinstance(line, str) else json.dumps(line)) + "\n")
        self.process.stdin.flush()

    def shows(self, text: str, seconds=WAIT) -> None:
        until(lambda: text in self.out, seconds, lambda: f"{text!r} on screen:\n{self.out}")

    def eof(self) -> None:
        self.process.stdin.close()

    def exits(self, seconds=WAIT) -> int:
        try:
            code = self.process.wait(seconds)
        except subprocess.TimeoutExpired:
            raise AssertionError(f"still running after {seconds}s:\n{self.out}") from None
        self.reader.join(2)
        return code

    def ends(self) -> int:
        """Nothing more is typed; its exit status, once it is done."""
        self.eof()
        return self.exits()

    def signal(self, sig) -> None:
        """As a terminal does: to all of them."""
        os.killpg(self.process.pid, sig)

    def stop(self) -> None:
        for sig in signal.SIGTERM, signal.SIGKILL:
            if self.process.poll() is None:
                self.signal(sig)
                try:
                    self.process.wait(4)
                except subprocess.TimeoutExpired:
                    pass


@pytest.fixture
def model(request):
    """The model, by the provider the test names, or the environment, or openai."""
    model = Model(getattr(request, "param", os.environ.get("AKERN_PROVIDER", "openai")))
    yield model
    model.server.shutdown()
    assert not model.refused, "a real server would not take this"


@pytest.fixture
def session(tmp_path):
    return tmp_path / "s"


@pytest.fixture
def akern(tmp_path, model, session):
    """Starts one, on the same session each time, unless told another, or None."""
    started = []

    def start(session=session, **env) -> Akern:
        args = [str(session)] if session else []
        started.append(agent := Akern(tmp_path, environment(model, tmp_path, **env), args))
        return agent
    yield start
    for agent in started:
        agent.stop()


class Nap:
    """A sleep no one else runs, so it can be looked for."""

    def __init__(self):
        self.command = f"sleep 47.{int.from_bytes(os.urandom(4)):010d}"

    @property
    def runs(self) -> bool:
        ps = subprocess.run(["ps", "-A", "-o", "args="], capture_output=True, text=True).stdout
        return self.command in ps.splitlines()


@pytest.fixture
def nap():
    return Nap()
