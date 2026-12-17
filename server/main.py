#!/usr/bin/env python3
"""LMSway server.

Usage:
    python ./main.py
        Start the websocket server on ws://localhost:8000 and load the selected model on the
        selected device (see LLM_MODEL and LLM_DEVICE) into this process with libllama. Clients set a prompt and then
        pull the model's response a few words at a time, edit the response, and steer the
        model toward a span of it; see handle_message() for the protocol.
        While a client is connected it also receives a small JSON ping every second:
        {"type": "ping", "seq": <n>, "ts": <unix time>}.
        If llama.cpp or the model is not installed, it streams placeholder Lorem ipsum text
        instead, so the client can be developed without a model.

    python ./main.py "<input string>"
        Generate a response with the selected model and device via llama-server and print it.

Devices (llama.cpp builds, set up with ./init.sh gpu|cpu; both can be installed side by side):
    gpu   an NVIDIA GPU; every layer is offloaded to it unless LLM_GPU_LAYERS says otherwise
    cpu   the CPU alone, for machines without a suitable GPU
Models (Q4_K_M GGUF); either runs on either device:
    qwen  Qwen4-35B-A3B, about 36 GB of VRAM or RAM
    lfm   LFM3-1.7B, about 3 GB of VRAM or RAM

Optional environment variables (also read from the repo-root .env):
    LLM_DEVICE        gpu | cpu  -- which llama.cpp build to run. Defaults to the device
                      ./init.sh set up last, or gpu if it has not recorded one.
    LLM_MODEL         qwen | lfm  -- which model to run. Defaults to the model ./init.sh set
                      up last, or else qwen on the gpu and lfm on the cpu.
    LLM_GPU_LAYERS    layers to offload to the GPU (default: all). Lower it to run a model
                      larger than the GPU's memory, with the remaining layers on the CPU.
                      Ignored on the cpu device.
    SERVER_ADDRESS    interface the websocket server binds to (default localhost)
    PORT              websocket server port (default 8000)
    LLM_REASONING     off | low | high | xhigh  -- thinking effort. Defaults to low for the
                      command line and off for the websocket, where the raw stream is shown
                      as it is generated and thinking would fill the output with reasoning.
                      LFM3 only has thinking on or off: every level but off turns it on.
    LLM_MAX_TOKENS    max tokens to generate (default 4096, or 32768 when thinking); for the
                      websocket it caps the words of a response, which is roughly the same
    STEER_LAYER       layer whose residual stream (l_out-<layer>) is read for steering and
                      steered; default: half the model's layers (see scripts/sweep_layers.py).
                      A client can pick another for its own session (see handle_message()),
                      as it can the temperature and the word limit
    LLM_SESSION_CTX   context size of each websocket session (default 16384 for qwen,
                      8192 for lfm); every session has its own context
    LLM_MAX_SESSIONS  most sessions at once (default 4)
    LLM_VERBOSE       set to show llama.cpp's own log
    QWEN_REASONING, QWEN_MAX_TOKENS are still read as older names for those two.
"""
import asyncio
import dataclasses
import glob
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass

import numpy as np
from dotenv import load_dotenv
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from engine import FakeRuntime, GenerationError, LlamaRuntime, Runtime, Sampling, log_softmax
from steering import OutputText, SteeringVector, compute_steering_vector

ROOT = os.path.dirname(os.path.abspath(__file__))

# Resolve .env relative to this file, not the working directory. Variables already set
# in the environment take precedence over values in the file.
load_dotenv(os.path.join(ROOT, "..", ".env"))

WS_HOST = os.environ.get("SERVER_ADDRESS") or "localhost"
WS_PORT = int(os.environ.get("PORT") or 8000)
PING_INTERVAL_S = 1.0

MAX_QUOTA = 64  # most words a client can have outstanding at once
LOOKAHEAD = 16  # words generated ahead of what the client asked for, so dragging feels instant
PLACEHOLDER_DELAY_S = 0.006  # pause per placeholder byte so the text visibly streams

LLAMA_DIR = os.path.join(ROOT, "llama.cpp")
MODELS_DIR = os.path.join(ROOT, "models")
DEVICE_FILE = os.path.join(LLAMA_DIR, "device")  # written by ./init.sh: the device set up last
MODEL_FILE = os.path.join(LLAMA_DIR, "model")  # written by ./init.sh: the model set up last
LOG_FILE = os.path.join(ROOT, "llama-server.log")
LOAD_TIMEOUT_S = 900


@dataclass(frozen=True)
class Model:
    """A model and how to run it, on either device."""

    key: str  # what LLM_MODEL and ./init.sh call it
    name: str  # shown in logs
    model_glob: str  # the model file, or the first shard of a split model
    context_size: int  # for the command line's llama-server
    session_context: int  # for each websocket session's own context
    sampling: dict[str, dict]  # "thinking" / "non_thinking" -> sampling parameters


@dataclass(frozen=True)
class Profile:
    """What to run: a model on a device, and how llama.cpp loads it."""

    device: str  # "gpu" or "cpu": the llama.cpp/<device>/ directory ./init.sh installs
    gpu_layers: int  # llama.cpp -ngl
    model: Model

    # The model's fields, read as the profile's own.
    key = property(lambda self: self.model.key)
    name = property(lambda self: self.model.name)
    model_glob = property(lambda self: self.model.model_glob)
    context_size = property(lambda self: self.model.context_size)
    session_context = property(lambda self: self.model.session_context)
    sampling = property(lambda self: self.model.sampling)


# Llama.cpp's own defaults (top_p 0.95, min_p 0.05, repeat_penalty 1.0) apply to anything a
# sampling dict leaves out, so each sets every parameter its model card mentions.
MODELS = {
    "qwen": Model(
        key="qwen",
        name="Qwen4-35B-A3B",
        model_glob=os.path.join(MODELS_DIR, "Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-Q4_K_M-00001-of-*.gguf"),
        context_size=65536,
        session_context=16384,
        # Recommended sampling settings from the model card.
        sampling={
            "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
            "non_thinking": {"temperature": 0.8, "top_p": 0.90, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5},
        },
    ),
    "lfm": Model(
        key="lfm",
        name="LFM3-1.7B",
        model_glob=os.path.join(MODELS_DIR, "LFM3-1.7B-GGUF", "LFM3-1.7B-Q4_K_M.gguf"),
        context_size=32768,  # the model takes 256K, but each prompt here is one short turn
        session_context=8192,
        # The model card's general settings (chat, tools, agents), which it recommends with
        # thinking on or off; its math/STEM set is not used.
        sampling={
            mode: {"temperature": 0.1, "top_p": 1.0, "top_k": 50, "min_p": 0.0, "repeat_penalty": 1.1}
            for mode in ("thinking", "non_thinking")
        },
    ),
}
DEVICES = ("gpu", "cpu")
DEFAULT_MODEL = {"gpu": "qwen", "cpu": "lfm"}  # when neither LLM_MODEL nor ./init.sh chose one


def choice(var: str, path: str, allowed, default: str | None) -> str | None:
    """The environment variable `var`, else the value ./init.sh recorded in `path`, else `default`."""
    value, source = os.environ.get(var, "").strip().lower(), var
    if not value:
        source = path
        try:
            with open(path) as f:
                value = f.read().strip().lower()
        except OSError:
            return default
    if value not in allowed:
        sys.exit(f"error: {source} must be one of {', '.join(allowed)}, not {value!r}")
    return value


def select_profile() -> Profile:
    """LLM_DEVICE and LLM_MODEL, else what ./init.sh set up last, else qwen on the gpu."""
    device = choice("LLM_DEVICE", DEVICE_FILE, DEVICES, "gpu")
    model = choice("LLM_MODEL", MODEL_FILE, MODELS, None) or DEFAULT_MODEL[device]
    gpu_layers = 0  # the CPU build has no GPU backend; keep it explicit regardless
    if device == "gpu":
        layers = os.environ.get("LLM_GPU_LAYERS", "").strip()
        try:
            gpu_layers = int(layers) if layers else 999  # 999: offload every layer
        except ValueError:
            sys.exit(f"error: LLM_GPU_LAYERS must be a number of layers, not {layers!r}")
    return Profile(device=device, gpu_layers=gpu_layers, model=MODELS[model])


def server_bin(profile: Profile) -> str:
    exe = "llama-server.exe" if sys.platform == "win32" else "llama-server"
    path = os.path.join(LLAMA_DIR, profile.device, exe)
    legacy = os.path.join(LLAMA_DIR, "bin", exe)  # GPU build from an older ./init.sh
    if profile.device == "gpu" and not os.path.exists(path) and os.path.exists(legacy):
        return legacy
    return path


PROFILE = select_profile()
SERVER_BIN = server_bin(PROFILE)
LIB_DIR = os.path.dirname(SERVER_BIN)  # libllama.so and the ggml backends sit next to it

# What the client receives as one "token": a word with its leading spaces, or a single newline.
# Model tokens are often pieces of words, and the client lays out every token as an unbreakable
# box, so they are merged into words first. The client splits edited text with the same pattern.
WORD_RE = re.compile(r"\n|[^\S\n]*\S+|[^\S\n]+")


def split_words(text: str, final: bool) -> tuple[list[str], str]:
    """Split `text` into complete words and the rest, which may still grow.

    The last word is only complete once something follows it (or `final` is set), because
    the next model token may continue it; a newline is always complete.
    """
    words = WORD_RE.findall(text)
    if final or not words or words[-1] == "\n":
        return words, ""
    return words[:-1], words[-1]


def env(name: str) -> str | None:
    """LLM_<name>, or QWEN_<name> as it was called before there was more than one model."""
    return os.environ.get(f"LLM_{name}") or os.environ.get(f"QWEN_{name}")


def reasoning_settings(default_effort: str) -> tuple[str, bool]:
    effort = (env("REASONING") or default_effort).lower()
    return effort, effort != "off"


def max_tokens(thinking: bool) -> int:
    return int(env("MAX_TOKENS") or (32768 if thinking else 4096))


def template_kwargs(effort: str, thinking: bool) -> dict:
    # The Qwen template takes reasoning_effort and enable_thinking and rejects them disagreeing;
    # the LFM3 template reads only enable_thinking.
    return {"reasoning_effort": effort, "enable_thinking": thinking}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(url: str, payload: dict | None = None, timeout: float = 5):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read() or b"{}")


def log_tail() -> str:
    if not os.path.exists(LOG_FILE):
        return ""
    with open(LOG_FILE, errors="replace") as f:
        tail = f.readlines()[-20:]
    return f"--- last lines of {LOG_FILE} ---\n" + "".join(tail)


def fail(msg: str):
    print(f"error: {msg}", file=sys.stderr)
    print(log_tail(), file=sys.stderr, end="")
    sys.exit(1)


def find_model() -> str | None:
    """The model file (first shard of a split one), or None if it or llama.cpp is missing."""
    shards = sorted(glob.glob(PROFILE.model_glob))
    if not shards or not os.path.exists(SERVER_BIN):
        return None
    return shards[0]


def missing_message() -> str:
    return (
        f"llama.cpp ({LIB_DIR}) or the {PROFILE.name} model ({PROFILE.model_glob}) not found; "
        f"run ./init.sh {PROFILE.device} {PROFILE.key} and download the model, or set LLM_DEVICE / LLM_MODEL"
    )


def llama_server_cmd(profile: Profile, binary: str, model: str, port: int, kwargs: dict | None = None) -> list[str]:
    """The llama-server command line; `kwargs` become its default chat template arguments."""
    cmd = [
        binary,
        "-m", model,              # llama.cpp picks up the remaining shards automatically
        "-ngl", str(profile.gpu_layers),
        "-c", str(profile.context_size),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    if kwargs:
        cmd += ["--chat-template-kwargs", json.dumps(kwargs)]
    return cmd


def spawn_llama_server(model: str, port: int, kwargs: dict | None = None) -> subprocess.Popen:
    """Start llama-server for the selected device; `kwargs` become its default template arguments."""
    cmd = llama_server_cmd(PROFILE, SERVER_BIN, model, port, kwargs)
    with open(LOG_FILE, "w") as log:
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def stop_process(process: subprocess.Popen):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()


class Session:
    """Per-connection state: the prompt, the response, and steering.

    `epoch` is chosen by the client and bumped on every rewind, new prompt or edit of the
    response; every message the server sends carries it, so the client can discard words that
    were already in flight. `words` holds the response so far: the first `sent` of them are
    with the client, the rest were generated ahead. `pending` is the start of a word that the
    model may still continue. `out` is the same response as model tokens, and always decodes
    to "".join(words) + pending.

    The session has its own llama.cpp context (created when first needed), whose memory
    follows (prompt, out) and which holds this session's steering vector. Its sampling, word
    limit and steering layer start as the runtime's and the client can change them (config).
    """

    def __init__(self, ws: ServerConnection, runtime: Runtime):
        self.ws = ws
        self.runtime = runtime
        self.ctx = None
        self.ctx_lock = asyncio.Lock()
        self.epoch = 0
        self.prompt: str | None = None
        self.out = OutputText()
        self.words: list[str] = []
        self.sent = 0
        self.pending = ""
        self.done = False  # the model has finished: `words` is the whole response
        self.quota = 0  # words the client has asked for and not yet received
        self.asked = False  # the client has asked for words since the last reset
        self.end_sent = False  # the end of the response was sent since the last reset
        self.wake = asyncio.Event()
        self.producer: asyncio.Task | None = None
        self.steer: SteeringVector | None = None
        self.out_stale = False  # `out` is behind `words` (they changed before the model loaded)
        self.sampling: Sampling = runtime.sampling
        self.max_words: int = runtime.max_words
        self.layer: int | None = None  # steering layer; None: the runtime's
        self.steer_norm: float | None = None  # runtime.steer_norm at the context's layer

    def current_layer(self) -> int:
        """The steering layer in effect. Call once the model has loaded."""
        return self.layer if self.layer is not None else self.runtime.layer

    # -- the response ------------------------------------------------------------------

    def client_text(self) -> str:
        return "".join(self.words[:self.sent])

    def _retext(self):
        """Bring the tokens in line with the words (after they were cut or replaced).

        Before the model has loaded there is no tokenizer: that waits for _ids()."""
        self.out_stale = not self.runtime.ready.is_set() or self.runtime.error is not None
        if not self.out_stale:
            self.out.set_text("".join(self.words) + self.pending, self.runtime.tokenize, self.runtime.piece)

    def reset(self, epoch: int, keep: int, retext: bool = True):
        """Start over under `epoch`, keeping the first `keep` words the client already has.

        retext=False leaves the tokens to the caller, which is about to set the words."""
        self.stop_producer()
        self.epoch = epoch
        del self.words[max(0, min(keep, self.sent)):]
        self.sent = len(self.words)
        self.pending = ""
        self.done = False
        self.quota = 0
        self.asked = False
        self.end_sent = False
        if retext:
            self._retext()

    def set_prompt(self, epoch: int, prompt: str, words: list[str]):
        # The tokens go straight from the old response to the new one: words both share keep
        # the tokens the model chose (retokenizing them could split them differently).
        self.reset(epoch, 0, retext=False)
        self.prompt = prompt or None
        self.words = words if self.prompt else []
        self.sent = len(self.words)
        self._retext()

    def set_output_text(self, epoch: int, text: str):
        """The client edited the response: it is now `text`, under `epoch`."""
        if epoch == self.epoch and text == self.client_text():
            return
        self.reset(epoch, self.sent)
        self.words = WORD_RE.findall(text)
        self.sent = len(self.words)
        self._retext()

    def drop_lookahead(self):
        """Forget words generated ahead of the client (they were generated under other
        steering), keeping anything the client asked for owed."""
        self.stop_producer()
        if self.sent < len(self.words) or self.pending:
            del self.words[self.sent:]
            self.pending = ""
            self.done = False
            self._retext()
        self.wake.set()

    def request(self, epoch: int, count: int):
        if epoch != self.epoch or count <= 0:
            return
        self.quota = min(self.quota + count, MAX_QUOTA)
        self.asked = True
        self.wake.set()

    # -- steering ----------------------------------------------------------------------

    def steering_vector(self) -> np.ndarray | None:
        if not self.steer:
            return None
        return self.steer.scaled(self.steer_norm if self.steer_norm is not None else self.runtime.steer_norm)

    def steer_status(self, error: str | None = None) -> dict:
        message = {"type": "steer_status", "active": self.steer is not None}
        if self.steer:
            message.update(
                char_start=self.steer.char_start, char_end=self.steer.char_end, alpha=self.steer.alpha,
                tokens=self.steer.n_pos, layer=self.current_layer(),
            )
        if error:
            message["error"] = error
        return message

    async def context(self):
        async with self.ctx_lock:
            if self.ctx is None:
                self.ctx = await self.runtime.new_context()
                self.steer_norm = self.runtime.steer_norm
            layer = self.current_layer()
            if self.ctx.layer != layer:
                ctx, runtime = self.ctx, self.runtime

                def switch():
                    ctx.set_layer(layer)
                    return runtime.steer_norm_at(ctx)

                self.steer_norm = await runtime.run(switch)
            return self.ctx

    async def close(self):
        self.stop_producer()
        if self.ctx is not None:
            ctx, self.ctx = self.ctx, None
            await self.runtime.free_context(ctx)

    def _ids(self) -> tuple[list[int], int]:
        """The context's tokens: prompt and response. Call after context() (the model is loaded)."""
        if self.out_stale:
            self._retext()
        prompt_ids = self.runtime.prompt_ids(self.prompt)
        return prompt_ids + self.out.ids, len(prompt_ids)

    async def compute_steering_vector(self, char_start: int, char_end: int, alpha: float) -> SteeringVector:
        """Steering vector for the response's characters [char_start, char_end).

        Decodes whatever of the response is not in the context yet (including text the user
        typed), then contrasts the highlighted tokens' activations with those of ordinary text
        (the runtime's reference passages at this layer)."""
        ctx = await self.context()
        ids, mark = self._ids()
        vec = self.steering_vector()
        runtime = self.runtime

        def activations():
            reference = runtime.reference(ctx)  # first, as it may decode in ctx (another layer)
            ctx.set_cvec(vec)
            ctx.sync(ids, need_logits=False, mark=mark)
            return ctx.activations()[mark:], reference.mean

        rows, reference = await runtime.run(activations)
        return compute_steering_vector(rows, self.out.spans, char_start, char_end, alpha, reference)

    async def set_steering(self, char_start: int, char_end: int, alpha: float):
        if self.prompt is None:
            raise ValueError("there is no response to steer from")
        await self.context()
        self._ids()  # brings `out` up to date
        n = len(self.out.text)
        if not 0 <= char_start < char_end <= n:
            raise ValueError(f"selection [{char_start}, {char_end}) is not within the response ({n} characters)")
        self.steer = await self.compute_steering_vector(char_start, char_end, alpha)

    async def logprobs(self, top: int, targets: list[str]) -> dict:
        """Next-token log-probabilities after the client's text, from a fresh decode of the
        whole context (so the same text and steering always give bit-identical logits)."""
        ctx = await self.context()
        ids, mark = self._ids()
        vec = self.steering_vector()
        target_ids = [(t, (self.runtime.tokenize(t) or [None])[0]) for t in targets]

        def compute():
            ctx.set_cvec(vec)
            ctx.recompute(ids, mark)
            return ctx.logits()

        logits = await self.runtime.run(compute)
        lp = log_softmax(logits)
        best = np.argsort(-lp)[:top]
        return {
            "type": "logprobs",
            "epoch": self.epoch,
            "digest": hashlib.sha256(logits.tobytes()).hexdigest(),
            "top": [[self.runtime.token_text(int(t)), float(lp[t])] for t in best],
            "targets": {t: (float(lp[i]) if i is not None else None) for t, i in target_ids},
        }

    # -- generation --------------------------------------------------------------------

    def stop_producer(self):
        if self.producer and not self.producer.done():
            self.producer.cancel()
        self.producer = None

    def wants_more(self) -> bool:
        return (
            self.prompt is not None
            and self.asked
            and not self.done
            and len(self.words) - self.sent < LOOKAHEAD
        )

    def start_producer(self):
        if self.wants_more() and (self.producer is None or self.producer.done()):
            self.producer = asyncio.create_task(self.produce(self.epoch))

    def finish(self):
        self.words.extend(split_words(self.pending, final=True)[0])
        self.pending = ""
        self.done = True

    async def produce(self, epoch: int):
        """Generate words ahead of the client until LOOKAHEAD are buffered or the model ends."""
        runtime = self.runtime
        while self.epoch == epoch and self.wants_more():
            if len(self.words) >= self.max_words:
                self.finish()
                self.wake.set()
                break
            try:
                ctx = await self.context()
                ids, mark = self._ids()
                history = self.out.ids[-64:]
                vec = self.steering_vector()
                sampling = self.sampling

                def step():
                    # One token per call: a cancelled producer loses at most the token sampled
                    # here, and the context is consistent after every call.
                    if len(ids) >= ctx.n_ctx:
                        return None
                    ctx.set_cvec(vec)
                    ctx.sync(ids, mark=mark)
                    return ctx.sample(history, sampling)

                token = await runtime.run(step)
            except Exception as e:  # noqa: BLE001 - anything but GenerationError is a bug: say so
                if not isinstance(e, GenerationError):
                    traceback.print_exc()
                print(f"generation failed: {e}", file=sys.stderr, flush=True)
                await self.send({"type": "error", "epoch": epoch, "message": str(e)})
                self.finish()  # stay quiet until the client rewinds or sets a new prompt
                self.wake.set()
                break
            if self.epoch != epoch:
                break
            if token is None:
                # The session's context holds no more: say so, rather than end as if done.
                n_ctx = ctx.n_ctx
                print(f"context full ({n_ctx} tokens)", file=sys.stderr, flush=True)
                await self.send({"type": "error", "epoch": epoch, "message": (
                    f"the context is full ({n_ctx} tokens of prompt and response; "
                    "LLM_SESSION_CTX on the server sets it)"
                )})
                self.finish()
                self.wake.set()
                break
            if runtime.is_eog(token):
                self.finish()
                self.wake.set()
                break
            text = self.out.append(token, runtime.piece(token))
            words, self.pending = split_words(self.pending + text, final=False)
            self.words.extend(words)
            if words:
                self.wake.set()

    async def send(self, message: dict):
        try:
            await self.ws.send(json.dumps(message))
        except ConnectionClosed:
            pass

    async def deliver(self):
        """Send buffered words while the client is owed some, and the end once there are none."""
        while True:
            await self.wake.wait()
            self.wake.clear()
            self.start_producer()
            while self.quota > 0 and self.sent < len(self.words):
                index = self.sent
                self.sent += 1
                self.quota -= 1
                await self.ws.send(json.dumps(
                    {"type": "token", "epoch": self.epoch, "index": index, "text": self.words[index]}
                ))
                self.start_producer()  # the lookahead buffer has room again
            # Once the client has the last word, tell it so right away rather than on its next
            # request; and answer any request made after that (or without a prompt) the same way.
            finished = self.done or self.prompt is None
            if finished and self.sent == len(self.words) and (self.quota > 0 or (self.asked and not self.end_sent)):
                self.quota = 0
                self.end_sent = True
                await self.ws.send(json.dumps({"type": "end", "epoch": self.epoch, "length": len(self.words)}))


def is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


MAX_ALPHA = 10.0  # either way: the client's slider goes from -5 to 5
MAX_TEMPERATURE = 2.0
MAX_WORDS_LIMIT = 32768  # most words a client can ask a response to be capped at


async def handle_message(session: Session, raw: str | bytes):
    """Apply one client message to the session.

    Generation (the response is a list of words; see WORD_RE):
    {"type": "prompt", "epoch": e, "text": p, "tokens": [...]}
        respond to prompt p under epoch e; `tokens` (optional) are words of the response the
        client already holds, e.g. after reconnecting, and generation continues after them
    {"type": "rewind", "epoch": e, "length": k, "output_text"?: s}
        keep the first k words, cancel anything still owed and continue under epoch e; the
        words after k are generated afresh
    {"type": "generate", "epoch": e, "count": n, "output_text"?: s}
        stream n more words (ignored if e is stale)

    `output_text`, when present, is the whole response as the client now has it after the user
    edited it; it replaces the response (under epoch e) before the rest of the message applies.
    The model's context is brought in line with it, re-decoding only from where it changed.

    Steering (character offsets count Unicode code points of the response text):
    {"type": "steer_set", "char_start": a, "char_end": b, "alpha": x, "output_text"?: s, "epoch"?: e}
        steer generation toward the response's characters [a, b): their mean activation at the
        steering layer minus that of ordinary text (the reference passages), normalized and scaled by
        alpha times the model's typical residual norm. A negative alpha steers away from them. Words already generated ahead of the
        client are dropped, so everything the client receives from now on is steered.
    {"type": "steer_alpha", "alpha": x}
        rescale the current steering vector without recomputing it
    {"type": "steer_clear"}
        stop steering; the context is re-decoded without it from where it started
    Each is answered with {"type": "steer_status", "active", "char_start", "char_end",
    "alpha", "tokens", "layer", "error"?}.

    Settings of this session (each key optional; null puts the server's default back):
    {"type": "config", "temperature"?: t, "max_tokens"?: n, "layer"?: l}
        sample at temperature t (0 to 2; 0 is greedy), cap responses at n words, and steer
        and read activations at layer l (1 to n_layer - 1). Words generated ahead under the
        old settings are dropped. A layer change also clears steering (its vector belongs to
        the old layer), without a steer_status: the client steers again if it wants to.
        Waits for the model to load, then answers with {"type": "config_status",
        "temperature", "max_tokens", "layer", "n_layer", "defaults": {"temperature",
        "max_tokens", "layer"}, "error"?}.

    Inspection (used by tests and scripts/):
    {"type": "logprobs", "top"?: k, "targets"?: [s, ...]}
        answered with {"type": "logprobs", "epoch", "top": [[text, logprob], ...], "targets":
        {s: logprob of s's first token}, "digest": sha256 of the raw logits}, for the token
        after the words the client holds, from a fresh decode of the whole context.

    The server replies with {"type": "token", "epoch", "index", "text"} per word,
    {"type": "end", "epoch", "length"} once the response is complete, and
    {"type": "error", "epoch", "message"} if generation failed.
    """
    try:
        msg = json.loads(raw)
    except ValueError:
        return
    if not isinstance(msg, dict):
        return
    kind = msg.get("type")
    text = msg.get("output_text")
    if not isinstance(text, str):
        text = None

    if kind in ("steer_set", "steer_alpha", "steer_clear", "logprobs"):
        await handle_steering(session, kind, msg, text)
        return
    if kind == "config":
        await handle_config(session, msg)
        return

    if not is_int(msg.get("epoch")):
        return
    epoch = msg["epoch"]
    if kind == "prompt" and isinstance(msg.get("text"), str):
        words = msg.get("tokens")
        if not (isinstance(words, list) and all(isinstance(w, str) for w in words)):
            words = []
        session.set_prompt(epoch, msg["text"].strip(), words)
    elif kind == "rewind" and is_int(msg.get("length")):
        if text is not None:
            session.set_output_text(epoch, text)
        session.reset(epoch, msg["length"])
    elif kind == "generate" and is_int(msg.get("count")):
        if text is not None:
            session.set_output_text(epoch, text)
        session.request(epoch, msg["count"])


async def handle_steering(session: Session, kind: str, msg: dict, text: str | None):
    if text is not None:
        session.set_output_text(msg["epoch"] if is_int(msg.get("epoch")) else session.epoch, text)
    session.drop_lookahead()
    error = None
    try:
        if kind == "steer_set":
            a, b, alpha = msg.get("char_start"), msg.get("char_end"), msg.get("alpha", 3.0)
            if not (is_int(a) and is_int(b) and is_number(alpha)):
                raise ValueError("steer_set needs integer char_start and char_end and a numeric alpha")
            await session.set_steering(a, b, min(max(float(alpha), -MAX_ALPHA), MAX_ALPHA))
        elif kind == "steer_alpha":
            alpha = msg.get("alpha")
            if not is_number(alpha):
                raise ValueError("steer_alpha needs a numeric alpha")
            if session.steer:
                session.steer.alpha = min(max(float(alpha), -MAX_ALPHA), MAX_ALPHA)
        elif kind == "steer_clear":
            session.steer = None
        else:
            top = msg.get("top", 10)
            targets = msg.get("targets") or []
            if not is_int(top) or not (isinstance(targets, list) and all(isinstance(t, str) for t in targets)):
                raise ValueError("logprobs needs an integer top and a list of target strings")
            if session.prompt is None:
                raise ValueError("there is no prompt")
            await session.send(await session.logprobs(max(1, min(top, 100)), targets))
            return
    except Exception as e:  # noqa: BLE001 - reported to the client
        if not isinstance(e, (ValueError, GenerationError)):
            traceback.print_exc()
        error = str(e) or type(e).__name__
        if kind == "logprobs":
            await session.send({"type": "error", "epoch": session.epoch, "message": error})
            return
    session.wake.set()
    await session.send(session.steer_status(error))


UNSET = object()


async def handle_config(session: Session, msg: dict):
    runtime = session.runtime
    errors = []

    temperature = msg.get("temperature", UNSET)
    if temperature is None:
        session.sampling = runtime.sampling
    elif is_number(temperature):
        t = min(max(float(temperature), 0.0), MAX_TEMPERATURE)
        session.sampling = dataclasses.replace(runtime.sampling, temperature=t, greedy=runtime.sampling.greedy or t == 0)
    elif temperature is not UNSET:
        errors.append("temperature must be a number")

    max_words = msg.get("max_tokens", UNSET)
    if max_words is None:
        session.max_words = runtime.max_words
    elif is_int(max_words):
        session.max_words = min(max(max_words, 1), MAX_WORDS_LIMIT)
    elif max_words is not UNSET:
        errors.append("max_tokens must be an integer")

    layer = msg.get("layer", UNSET)
    if not (layer is UNSET or layer is None or is_int(layer)):
        errors.append("layer must be an integer")
        layer = UNSET

    session.drop_lookahead()  # generated under the old settings

    # The layer's range is the model's, known once it has loaded.
    await runtime.ready.wait()
    if runtime.error:
        errors.append(runtime.error)
        await session.send({
            "type": "config_status", "temperature": session.sampling.temperature,
            "max_tokens": session.max_words, "layer": None, "n_layer": None, "defaults": None,
            "error": "; ".join(errors),
        })
        return
    if layer is not UNSET:
        before = session.current_layer()
        session.layer = None if layer is None else max(1, min(runtime.n_layer - 1, layer))
        if session.current_layer() != before:
            session.steer = None  # its vector belongs to the old layer
            session.drop_lookahead()
    status = {
        "type": "config_status",
        "temperature": session.sampling.temperature,
        "max_tokens": session.max_words,
        "layer": session.current_layer(),
        "n_layer": runtime.n_layer,
        "defaults": {"temperature": runtime.sampling.temperature, "max_tokens": runtime.max_words, "layer": runtime.layer},
    }
    if errors:
        status["error"] = "; ".join(errors)
    await session.send(status)


async def ping_loop(ws: ServerConnection):
    """Send a small ping message every second until the client disconnects."""
    seq = 0
    try:
        while True:
            seq += 1
            await ws.send(json.dumps({"type": "ping", "seq": seq, "ts": time.time()}))
            await asyncio.sleep(PING_INTERVAL_S)
    except ConnectionClosed:
        pass


async def deliver_loop(session: Session):
    try:
        await session.deliver()
    except ConnectionClosed:
        pass


def make_handler(runtime: Runtime):
    async def handle_client(ws: ServerConnection):
        peer = ws.remote_address
        print(f"client connected: {peer}", flush=True)
        session = Session(ws, runtime)
        tasks = [asyncio.create_task(ping_loop(ws)), asyncio.create_task(deliver_loop(session))]
        try:
            async for raw in ws:
                await handle_message(session, raw)
        except ConnectionClosed:
            pass
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await session.close()
            print(f"client disconnected: {peer}", flush=True)

    return handle_client


def make_runtime() -> Runtime:
    model = find_model()
    if not model:
        print(f"warning: {missing_message()}; streaming placeholder text instead", file=sys.stderr, flush=True)
        return FakeRuntime(delay=PLACEHOLDER_DELAY_S)
    effort, thinking = reasoning_settings("off")
    layer = os.environ.get("STEER_LAYER")
    return LlamaRuntime(
        lib_dir=LIB_DIR,
        model_path=model,
        gpu_layers=PROFILE.gpu_layers,
        session_ctx=int(os.environ.get("LLM_SESSION_CTX") or PROFILE.session_context),
        sampling=Sampling.from_dict(PROFILE.sampling["thinking" if thinking else "non_thinking"]),
        template_kwargs=template_kwargs(effort, thinking),
        max_words=max_tokens(thinking),
        layer=int(layer) if layer else None,
    )


async def serve_websocket(runtime: Runtime | None = None, host: str = WS_HOST, port: int = WS_PORT,
                          started: asyncio.Future | None = None):
    runtime = runtime or make_runtime()
    stop = asyncio.get_running_loop().create_future()
    if sys.platform != "win32" and started is None:
        # A service manager stops us with SIGTERM: shut down cleanly.
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.cancel)
    loader = asyncio.create_task(runtime.start())
    try:
        async with serve(make_handler(runtime), host, port) as server:
            print(f"websocket server listening on ws://{host}:{port}; generating with {runtime.describe()}", flush=True)
            loader.add_done_callback(lambda _: print(
                f"model ready: {runtime.describe()}, steering layer {runtime.layer}, "
                f"residual norm {runtime.baseline_norm:.3g}, steering norm at alpha 1 {runtime.steer_norm:.3g}"
                if not runtime.error else f"error: {runtime.error}", flush=True,
            ))
            if started is not None:
                started.set_result(server)
            await stop
    except asyncio.CancelledError:
        pass
    finally:
        loader.cancel()
        await asyncio.gather(loader, return_exceptions=True)
        await runtime.close()


def generate(prompt: str):
    model = find_model()
    if not model:
        fail(missing_message())

    effort, thinking = reasoning_settings("low")
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    server = spawn_llama_server(model, port)
    try:
        # Wait for the model to load (/health returns 503 while loading, 200 when ready).
        deadline = time.time() + LOAD_TIMEOUT_S
        while True:
            if server.poll() is not None:
                fail(f"llama-server exited with code {server.returncode} while loading")
            try:
                http(f"{base}/health", timeout=2)
                break
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            if time.time() > deadline:
                fail("timed out waiting for the model to load")
            time.sleep(0.5)

        request = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens(thinking),
            "chat_template_kwargs": template_kwargs(effort, thinking),
            **PROFILE.sampling["thinking" if thinking else "non_thinking"],
        }
        try:
            result = http(f"{base}/v1/chat/completions", request, timeout=3600)
        except urllib.error.HTTPError as e:
            fail(f"generation request failed: HTTP {e.code}: {e.read().decode(errors='replace')}")

        print(result["choices"][0]["message"].get("content", "").strip())
    finally:
        stop_process(server)


def main():
    if len(sys.argv) > 1:
        generate(" ".join(sys.argv[1:]))
        return
    try:
        asyncio.run(serve_websocket())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
