# akern-tests

The tests of akern, the same for every version of it, whatever it is written in:
[akern-python](https://github.com/wrongbad/akern-python) and
[akern-bash](https://github.com/wrongbad/akern-bash) both pass them.

```bash
AKERN=path/to/akern uv run pytest      # the command to test; akern, if unset
```

It needs [uv](https://docs.astral.sh/uv/), but no key and no network, and takes
about 20 seconds.

They are strictly from outside. A test plays both sides: it types, as a person
does, and it is the model, answering each request by hand.

```python
def test_steer(akern, model):
    agent = akern()
    agent.type("go")
    model.turn().call("sleep 5; echo out")    # the model's reply: a command to run
    agent.type("steer")                       # typed while it runs
    turn = model.turn()                       # the next request
    assert turn.heard == "steer"
```

So what a test can look at is what anyone could: the requests, the screen, the
exit status, the session's files, and what commands did to the world. If a test
would need to know what an akern is made of, it does not belong here.

| | |
|---|---|
| [`test_kernel.py`](test_kernel.py) | what does not depend on the provider: typing, calls, jobs, aborts, signals, resuming, the context. `AKERN_PROVIDER` picks the one it goes through (`openai` if unset) |
| [`test_providers.py`](test_providers.py) | each provider: `openai`, `anthropic`, `claude` |
| [`model.py`](model.py) | the model: a server that speaks Chat Completions and Anthropic's Messages, and refuses, as the real ones do, a call left without a result, or thinking whose conversation was changed |
| [`mock/claude`](mock/claude) | a stand-in for Claude Code's command line, which asks that server |
| [`conftest.py`](conftest.py) | akern, run as a person would |

## What an akern is, to be tested

- `akern [SESSION]`: types come in on stdin, a line at a time; `{` starts a
  command: `send` (`"when":"now"` interrupts) or `abort` (`"jobs":true`).
- `AKERN_PROVIDER`, `AKERN_MODEL`, `AKERN_EFFORT` and `AKERN_SHELL` say the
  rest. The tests set `AKERN_SHELL=bash`, as that is what their commands are
  written for.
- `SESSION` holds every event, one JSON object per line, and
  `SESSION.d/context.jsonl` what the model is sent, for it to edit.
