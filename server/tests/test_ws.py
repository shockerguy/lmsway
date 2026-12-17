"""The websocket protocol end to end: generate, edit the response, steer toward text the user
typed, generate under steering, and clear it again.

Runs against the fake model always, and against the real one when it is installed (as on the
server: ./init.sh cpu or gpu and the model downloaded).
"""
import asyncio
import json
import socket

import numpy as np
import pytest
from websockets.asyncio.client import connect

import main
from engine import FakeRuntime

TYPED = " Arr, matey! Hoist the sails, ye scurvy pirates, and sail for the treasure!"
TARGETS = [" Arr", " matey", " pirates", " treasure", " ye", " sails", " Ahoy"]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Client:
    def __init__(self, ws):
        self.ws = ws
        self.epoch = 0

    async def send(self, **message):
        await self.ws.send(json.dumps(message))

    async def recv(self, *types, timeout=600):
        """The next message of one of `types` (pings and stale messages are skipped)."""
        while True:
            message = json.loads(await asyncio.wait_for(self.ws.recv(), timeout))
            if message["type"] in types:
                return message

    async def words(self, count: int, start: int) -> tuple[list[str], bool]:
        """Ask for `count` words after the first `start`; returns them and whether it ended."""
        await self.send(type="generate", epoch=self.epoch, count=count)
        words = []
        while len(words) < count:
            m = await self.recv("token", "end", "error")
            if m["type"] == "error":
                pytest.fail(m["message"])
            if m["epoch"] != self.epoch:
                continue
            if m["type"] == "end":
                return words, True
            assert m["index"] == start + len(words)
            words.append(m["text"])
        return words, False

    async def logprobs(self, **extra) -> dict:
        await self.send(type="logprobs", top=20, targets=TARGETS, **extra)
        m = await self.recv("logprobs", "error")
        assert m["type"] == "logprobs", m
        return m


def real_runtime():
    if not main.find_model():
        pytest.skip("the model is not installed")
    return main.make_runtime()


@pytest.fixture(params=["fake", "real"])
def runtime(request):
    return FakeRuntime() if request.param == "fake" else real_runtime()


async def run_server(runtime):
    started = asyncio.get_running_loop().create_future()
    port = free_port()
    task = asyncio.create_task(main.serve_websocket(runtime, "127.0.0.1", port, started))
    await started
    await runtime.ready.wait()
    assert runtime.error is None, runtime.error
    return task, port


def mean_target(m: dict) -> float:
    return float(np.mean([v for v in m["targets"].values() if v is not None]))


def test_edit_steer_generate_clear(runtime):
    asyncio.run(edit_steer_generate_clear(runtime))


async def edit_steer_generate_clear(runtime):
    task, port = await run_server(runtime)
    try:
        async with connect(f"ws://127.0.0.1:{port}", max_size=None) as ws:
            c = Client(ws)
            c.epoch = 1
            await c.send(type="prompt", epoch=1, text="Write one sentence about the weather.", tokens=[])
            words, ended = await c.words(8, 0)
            assert words

            # The user types into the response; nothing is sent until steering or generation.
            text = "".join(words).rstrip() + TYPED
            c.epoch = 2
            baseline = await c.logprobs(output_text=text, epoch=2)
            assert baseline["epoch"] == 2

            # Highlight what the user typed (code point offsets) and steer toward it.
            start = len(text) - len(TYPED) + 1
            await c.send(type="steer_set", char_start=start, char_end=len(text), alpha=1.0)
            status = await c.recv("steer_status")
            assert status["active"] and status.get("error") is None, status
            assert status["char_start"] == start and status["char_end"] == len(text) and status["tokens"] > 0
            steered = await c.logprobs()
            assert steered["digest"] != baseline["digest"]
            if not isinstance(runtime, FakeRuntime):
                # The next-token distribution moves toward the highlighted style.
                assert mean_target(steered) > mean_target(baseline) + 0.25, (baseline["targets"], steered["targets"])

            # A stronger steer moves it further, without recomputing the vector.
            await c.send(type="steer_alpha", alpha=2.0)
            status = await c.recv("steer_status")
            assert status["active"] and status["alpha"] == 2.0
            stronger = await c.logprobs()
            assert stronger["digest"] not in (baseline["digest"], steered["digest"])
            if not isinstance(runtime, FakeRuntime):
                assert mean_target(stronger) > mean_target(steered), (steered["targets"], stronger["targets"])

            # Editing the prompt keeps steering on: what is decoded again (from the first token
            # that changed) is decoded under the vector, so it still moves the distribution.
            n_words = len(main.WORD_RE.findall(text))
            c.epoch = 20
            await c.send(type="prompt", epoch=20, text="Write two sentences about the weather.",
                         tokens=main.WORD_RE.findall(text))
            await c.words(2, n_words)
            await c.send(type="prompt", epoch=21, text="Write one sentence about the weather.",
                         tokens=main.WORD_RE.findall(text))
            c.epoch = 21
            edited = await c.logprobs()
            await c.send(type="steer_alpha", alpha=0.0)
            status = await c.recv("steer_status")
            assert status["active"] and status["char_start"] == start and status["alpha"] == 0.0
            unsteered = await c.logprobs()
            assert edited["digest"] != unsteered["digest"]
            if not isinstance(runtime, FakeRuntime):
                assert mean_target(edited) > mean_target(unsteered) + 0.25, (unsteered["targets"], edited["targets"])
            await c.send(type="steer_alpha", alpha=2.0)
            await c.recv("steer_status")

            # Incremental generation continues after the edited text, under steering, without an
            # error (words() fails on one). The text is a finished sentence, so the model may as
            # well end the response there as go on.
            more, ended = await c.words(4, n_words)
            assert more or ended

            # Clearing steering restores the exact baseline logits for the same text.
            await c.send(type="rewind", epoch=3, length=n_words)
            c.epoch = 3
            await c.send(type="steer_clear")
            status = await c.recv("steer_status")
            assert not status["active"]
            cleared = await c.logprobs()
            assert cleared["digest"] == baseline["digest"]
            assert cleared["top"] == baseline["top"]

            # Steering a selection outside the response is refused, and changes nothing.
            await c.send(type="steer_set", char_start=len(text) + 5, char_end=len(text) + 9, alpha=1.0)
            status = await c.recv("steer_status")
            assert not status["active"] and status["error"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_edit_carried_by_generate_and_rewind():
    asyncio.run(edit_carried_by_generate_and_rewind())


async def edit_carried_by_generate_and_rewind():
    runtime = FakeRuntime()
    task, port = await run_server(runtime)
    try:
        async with connect(f"ws://127.0.0.1:{port}") as ws:
            c = Client(ws)
            c.epoch = 1
            await c.send(type="prompt", epoch=1, text="hi", tokens=[])
            words, _ = await c.words(6, 0)
            # The placeholder continues the lorem ipsum text only while the response is a
            # prefix of it: deleting the last two words and generating again carries on.
            kept = "".join(words[:4])
            c.epoch = 2
            await c.send(type="generate", epoch=2, count=2, output_text=kept)
            again = []
            while len(again) < 2:
                m = await c.recv("token")
                if m["epoch"] == 2:
                    assert m["index"] == 4 + len(again)
                    again.append(m["text"])
            assert again == words[4:6]
            # A rewind can carry an edit too: the rewind applies to the edited words.
            c.epoch = 3
            await c.send(type="rewind", epoch=3, length=1, output_text=kept + " foo bar")
            more, ended = await c.words(3, 1)
            assert more == words[1:4]
            # Text that leaves the placeholder makes it end.
            c.epoch = 4
            await c.send(type="generate", epoch=4, count=3, output_text="Something else")
            m = await c.recv("end")
            assert m["epoch"] == 4 and m["length"] == 2
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_config_and_negative_steering(runtime):
    asyncio.run(config_and_negative_steering(runtime))


async def config_and_negative_steering(runtime):
    task, port = await run_server(runtime)
    try:
        async with connect(f"ws://127.0.0.1:{port}") as ws:
            c = Client(ws)
            # Out-of-range values are clamped; the answer names the defaults.
            await c.send(type="config", temperature=9.0, max_tokens=0, layer=99)
            status = await c.recv("config_status")
            assert status.get("error") is None, status
            assert status["temperature"] == main.MAX_TEMPERATURE
            assert status["max_tokens"] == 1
            assert status["n_layer"] == runtime.n_layer and status["layer"] == runtime.n_layer - 1
            assert status["defaults"] == {
                "temperature": runtime.sampling.temperature, "max_tokens": runtime.max_words, "layer": runtime.layer,
            }

            # The word limit applies to this session's responses.
            c.epoch = 1
            await c.send(type="prompt", epoch=1, text="hi", tokens=[])
            words, ended = await c.words(4, 0)
            assert ended and len(words) < 4  # the cap counts words as they complete: roughly

            # Null puts the defaults back; a wrong type is reported and changes nothing else.
            await c.send(type="config", temperature=None, max_tokens=None, layer=None)
            status = await c.recv("config_status")
            assert (status["temperature"], status["max_tokens"], status["layer"]) == (
                runtime.sampling.temperature, runtime.max_words, runtime.layer)
            await c.send(type="config", layer="two")
            status = await c.recv("config_status")
            assert status["error"] and status["layer"] == runtime.layer

            c.epoch = 2
            await c.send(type="rewind", epoch=2, length=0)
            words, _ = await c.words(8, 0)

            # A negative strength steers away from the text, and is not clamped to zero.
            await c.send(type="steer_set", char_start=1, char_end=6, alpha=-1.5)
            status = await c.recv("steer_status")
            assert status["active"] and status["alpha"] == -1.5 and status["layer"] == runtime.layer
            away = await c.logprobs()
            await c.send(type="steer_alpha", alpha=1.5)
            status = await c.recv("steer_status")
            assert status["alpha"] == 1.5
            toward = await c.logprobs()
            assert away["digest"] != toward["digest"]
            await c.send(type="steer_alpha", alpha=-99.0)
            status = await c.recv("steer_status")
            assert status["alpha"] == -main.MAX_ALPHA

            # Another layer clears steering, whose vector belonged to the old one; steering
            # again works there, and generation goes on.
            await c.send(type="config", layer=1)
            status = await c.recv("config_status")
            assert status["layer"] == 1
            await c.send(type="steer_set", char_start=1, char_end=6, alpha=1.0)
            status = await c.recv("steer_status")
            assert status["active"] and status["layer"] == 1 and status.get("error") is None, status
            more, _ = await c.words(2, len(words))
            if isinstance(runtime, FakeRuntime):
                assert more
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_clearing_the_prompt_keeps_steering():
    asyncio.run(clearing_the_prompt_keeps_steering())


async def clearing_the_prompt_keeps_steering():
    """The client's Clear sends an empty prompt: the response goes, the steering vector stays."""
    runtime = FakeRuntime()
    task, port = await run_server(runtime)
    try:
        async with connect(f"ws://127.0.0.1:{port}") as ws:
            c = Client(ws)
            c.epoch = 1
            await c.send(type="prompt", epoch=1, text="hi", tokens=[])
            await c.words(8, 0)
            await c.send(type="steer_set", char_start=1, char_end=6, alpha=1.0)
            assert (await c.recv("steer_status"))["active"]
            c.epoch = 2
            await c.send(type="prompt", epoch=2, text="", tokens=[])
            words, ended = await c.words(4, 0)
            assert words == [] and ended
            c.epoch = 3
            await c.send(type="prompt", epoch=3, text="again", tokens=[])
            words, _ = await c.words(4, 0)
            assert words
            await c.send(type="steer_alpha", alpha=1.5)
            status = await c.recv("steer_status")
            assert status["active"] and status["alpha"] == 1.5
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_full_context_is_reported():
    asyncio.run(full_context_is_reported())


async def full_context_is_reported():
    """A response that fills the session's context ends with an error saying so, not silently."""
    runtime = FakeRuntime(session_ctx=400)  # room for the calibration text, not the whole placeholder
    task, port = await run_server(runtime)
    try:
        async with connect(f"ws://127.0.0.1:{port}") as ws:
            c = Client(ws)
            await c.send(type="prompt", epoch=1, text="hi", tokens=[])
            await c.send(type="generate", epoch=1, count=64)
            error = await c.recv("error")
            assert error["epoch"] == 1 and "context is full (400 tokens" in error["message"]
            end = await c.recv("end")
            assert end["epoch"] == 1 and 0 < end["length"] < runtime.max_words - 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
