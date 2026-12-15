#!/usr/bin/env python3
"""LMSway server.

Usage:
    python ./main.py
        Start the websocket server on ws://localhost:8000 and, in the background, llama-server
        with the model for the selected device (see LLM_DEVICE). Clients set a prompt and then
        pull the model's response a few words at a time; see handle_message() for the protocol.
        While a client is connected it also receives a small JSON ping every second:
        {"type": "ping", "seq": <n>, "ts": <unix time>}.
        If llama-server or the model is not installed (and LLAMA_SERVER_URL is not set), it
        streams placeholder Lorem ipsum text instead, so the client can be developed without
        a model.

    python ./main.py "<input string>"
        Generate a response with the selected device's model via llama.cpp and print it.

Devices (set up with ./init.sh gpu or ./init.sh cpu; both can be installed side by side):
    gpu   Qwen4-35B-A3B (Q4_K_M GGUF), every layer offloaded to the NVIDIA GPU
    cpu   LFM3-1.7B (Q4_K_M GGUF) on the CPU alone, for machines without a suitable GPU

Optional environment variables (also read from the repo-root .env):
    LLM_DEVICE        gpu | cpu  -- which device and model to run. Defaults to the device
                      ./init.sh set up last, or gpu if it has not recorded one.
    SERVER_ADDRESS    interface the websocket server binds to (default localhost)
    PORT              websocket server port (default 8000)
    LLAMA_SERVER_URL  use an already running llama-server at this URL instead of starting one;
                      LLM_DEVICE still picks the sampling settings, so match it to that model
    LLM_REASONING     off | low | high | xhigh  -- thinking effort. Defaults to low for the
                      command line and off for the websocket, where the raw stream is shown
                      as it is generated and thinking would fill the output with reasoning.
                      LFM3 only has thinking on or off: every level but off turns it on.
    LLM_MAX_TOKENS    max tokens to generate (default 4096, or 32768 when thinking); for the
                      websocket it caps the words of a response, which is roughly the same
    QWEN_REASONING, QWEN_MAX_TOKENS are still read as older names for the two above.
"""
import asyncio
import glob
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx
from dotenv import load_dotenv
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

ROOT = os.path.dirname(os.path.abspath(__file__))

# Resolve .env relative to this file, not the working directory. Variables already set
# in the environment take precedence over values in the file.
load_dotenv(os.path.join(ROOT, "..", ".env"))

WS_HOST = os.environ.get("SERVER_ADDRESS") or "localhost"
WS_PORT = int(os.environ.get("PORT") or 8000)
PING_INTERVAL_S = 1.0

MAX_QUOTA = 64  # most words a client can have outstanding at once
LOOKAHEAD = 16  # words generated ahead of what the client asked for, so dragging feels instant
RETRY_DELAY_S = 2.0  # pause before retrying a generation request that broke off
# Most tokens one llama-server request may generate; longer responses take several requests.
# Requests are closed early once the lookahead is full, which should cancel them, and this
# bounds the work left over if it does not.
REQUEST_TOKENS = 256

# Placeholder output streamed when no model is available.
PLACEHOLDER_TEXT = (
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut "
    "labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud exercitation ullamco "
    "laboris nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in reprehenderit in "
    "voluptate velit esse cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat "
    "non proident, sunt in culpa qui officia deserunt mollit anim id est laborum. Sed ut "
    "perspiciatis unde omnis iste natus error sit voluptatem accusantium doloremque laudantium, "
    "totam rem aperiam, eaque ipsa quae ab illo inventore veritatis et quasi architecto beatae "
    "vitae dicta sunt explicabo. Nemo enim ipsam voluptatem quia voluptas sit aspernatur aut odit "
    "aut fugit, sed quia consequuntur magni dolores eos qui ratione voluptatem sequi nesciunt. "
    "Neque porro quisquam est, qui dolorem ipsum quia dolor sit amet, consectetur, adipisci velit, "
    "sed quia non numquam eius modi tempora incidunt ut labore et dolore magnam aliquam quaerat "
    "voluptatem. Ut enim ad minima veniam, quis nostrum exercitationem ullam corporis suscipit "
    "laboriosam, nisi ut aliquid ex ea commodi consequatur."
)
PLACEHOLDER_DELAY_S = 0.04  # pause between placeholder words so the text visibly streams

LLAMA_DIR = os.path.join(ROOT, "llama.cpp")
MODELS_DIR = os.path.join(ROOT, "models")
DEVICE_FILE = os.path.join(LLAMA_DIR, "device")  # written by ./init.sh: the device set up last
LOG_FILE = os.path.join(ROOT, "llama-server.log")
LOAD_TIMEOUT_S = 900


@dataclass(frozen=True)
class Profile:
    """What to run on one device: the model, how llama-server loads it, and how to sample."""

    device: str  # "gpu" or "cpu": also the llama.cpp/<device>/ directory ./init.sh installs
    name: str  # shown in logs
    model_glob: str  # the model file, or the first shard of a split model
    gpu_layers: int  # llama-server -ngl
    context_size: int
    sampling: dict[str, dict]  # "thinking" / "non_thinking" -> llama-server sampling parameters


# Llama-server's own defaults (top_p 0.95, min_p 0.05, repeat_penalty 1.0) apply to anything a
# sampling dict leaves out, so each sets every parameter its model card mentions.
PROFILES = {
    "gpu": Profile(
        device="gpu",
        name="Qwen4-35B-A3B",
        model_glob=os.path.join(MODELS_DIR, "Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-Q4_K_M-00001-of-*.gguf"),
        gpu_layers=999,  # offload every layer to the GPU
        context_size=65536,
        # Recommended sampling settings from the model card.
        sampling={
            "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
            "non_thinking": {"temperature": 0.8, "top_p": 0.90, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5},
        },
    ),
    "cpu": Profile(
        device="cpu",
        name="LFM3-1.7B",
        model_glob=os.path.join(MODELS_DIR, "LFM3-1.7B-GGUF", "LFM3-1.7B-Q4_K_M.gguf"),
        gpu_layers=0,  # the CPU build has no GPU backend; keep it explicit regardless
        context_size=32768,  # the model takes 256K, but each prompt here is one short turn
        # The model card's general settings (chat, tools, agents), which it recommends with
        # thinking on or off; its math/STEM set is not used.
        sampling={
            mode: {"temperature": 0.1, "top_p": 1.0, "top_k": 50, "min_p": 0.0, "repeat_penalty": 1.1}
            for mode in ("thinking", "non_thinking")
        },
    ),
}


def select_profile() -> Profile:
    """LLM_DEVICE, else the device ./init.sh set up last, else gpu."""
    device = os.environ.get("LLM_DEVICE", "").strip().lower()
    source = "LLM_DEVICE"
    if not device:
        source = DEVICE_FILE
        try:
            with open(DEVICE_FILE) as f:
                device = f.read().strip().lower()
        except OSError:
            device = "gpu"
    if device not in PROFILES:
        sys.exit(f"error: {source} must be one of {', '.join(PROFILES)}, not {device!r}")
    return PROFILES[device]


def server_bin(profile: Profile) -> str:
    path = os.path.join(LLAMA_DIR, profile.device, "llama-server")
    legacy = os.path.join(LLAMA_DIR, "bin", "llama-server")  # GPU build from an older ./init.sh
    if profile.device == "gpu" and not os.path.exists(path) and os.path.exists(legacy):
        return legacy
    return path


PROFILE = select_profile()
SERVER_BIN = server_bin(PROFILE)

# What the client receives as one "token": a word with its leading spaces, or a single newline.
# Model tokens are often pieces of words, and the client lays out every token as an unbreakable
# box, so they are merged into words first.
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
    # llama-server injects enable_thinking=true by default; the Qwen template rejects that
    # alongside reasoning_effort=off, so always send both consistently. The LFM3 template
    # reads only enable_thinking and ignores reasoning_effort.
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
    """The model file (first shard of a split one), or None if it or llama-server is missing."""
    shards = sorted(glob.glob(PROFILE.model_glob))
    if not shards or not os.path.exists(SERVER_BIN):
        return None
    return shards[0]


def missing_message() -> str:
    return (
        f"llama-server ({SERVER_BIN}) or the {PROFILE.name} model ({PROFILE.model_glob}) not found; "
        f"run ./init.sh {PROFILE.device} and download the model, or set LLM_DEVICE"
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


class GenerationError(Exception):
    """Generation cannot go on for this prompt; the message is shown to the client."""


class LlamaBackend:
    """Streams completions from llama-server, starting it first unless given a URL."""

    def __init__(self, url: str | None = None, model: str | None = None):
        self.model = model
        self.process: subprocess.Popen | None = None
        self.base = url.rstrip("/") if url else f"http://127.0.0.1:{free_port()}"
        self.ready = asyncio.Event()
        self.error: str | None = None  # set if llama-server failed to start
        self.client = httpx.AsyncClient(base_url=self.base, timeout=httpx.Timeout(600, connect=5))
        self.effort, self.thinking = reasoning_settings("off")
        self.sampling = PROFILE.sampling["thinking" if self.thinking else "non_thinking"]
        self.max_words = max_tokens(self.thinking)
        self.prompt_ids: dict[str, list] = {}  # templated and tokenized prompts, by prompt text

    def describe(self) -> str:
        return f"llama-server at {self.base}" + (f" ({os.path.basename(self.model)})" if self.model else "")

    async def start(self):
        """Start llama-server if we own it and wait until it has loaded the model."""
        if self.model:
            # The template arguments are also sent with every /apply-template request; making them
            # the server's defaults too covers a server that ignores them there.
            port = int(self.base.rsplit(":", 1)[1])
            self.process = spawn_llama_server(self.model, port, template_kwargs(self.effort, self.thinking))
        deadline = time.monotonic() + LOAD_TIMEOUT_S
        while True:
            if self.process and self.process.poll() is not None:
                self.error = f"llama-server exited with code {self.process.returncode} while loading"
                break
            try:
                if (await self.client.get("/health", timeout=2)).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                self.error = "timed out waiting for the model to load"
                break
            await asyncio.sleep(0.5)
        if self.error:
            print(f"error: {self.error}\n{log_tail()}", file=sys.stderr, flush=True)
        else:
            print(f"model ready: {self.describe()}", flush=True)
        self.ready.set()

    async def close(self):
        if self.process:
            await asyncio.to_thread(stop_process, self.process)
        await self.client.aclose()

    async def _post(self, path: str, payload: dict) -> dict:
        response = await self.client.post(path, json=payload)
        if response.status_code != 200:
            raise GenerationError(f"{path} failed: HTTP {response.status_code}: {response.text[:500]}")
        return response.json()

    async def _prompt_ids(self, prompt: str) -> list:
        """The prompt run through the chat template, as token ids (cached per prompt)."""
        if prompt not in self.prompt_ids:
            templated = await self._post("/apply-template", {
                "messages": [{"role": "user", "content": prompt}],
                "add_generation_prompt": True,
                "chat_template_kwargs": template_kwargs(self.effort, self.thinking),
            })
            # Tokenized here so the template's special tokens are parsed as such.
            tokenized = await self._post("/tokenize", {
                "content": templated["prompt"], "add_special": True, "parse_special": True,
            })
            ids = tokenized["tokens"]
            # A template that writes the BOS token itself (LFM3's does) gets a second one from
            # add_special when the model also asks for one; a doubled BOS hurts small models.
            if len(ids) >= 2 and ids[0] == ids[1]:
                ids = ids[1:]
            if len(self.prompt_ids) > 256:
                self.prompt_ids.clear()
            self.prompt_ids[prompt] = ids
        return self.prompt_ids[prompt]

    async def stream(self, prompt: str, generated: str, n_predict: int) -> AsyncIterator[tuple[str, str | None]]:
        """Continue the response to `prompt` after the text `generated`, by up to `n_predict` tokens.

        Yields (text, stop) per model token; stop is None until the last, then "end" if the
        response is complete or "limit" if this request reached its token limit first.
        Closing the generator early closes the HTTP stream, which makes llama-server drop
        the request.
        """
        await self.ready.wait()
        if self.error:
            raise GenerationError(self.error)
        prompt_ids = await self._prompt_ids(prompt)
        # The response so far goes back as text: stream chunks lose the ids of tokens that end
        # inside a multi-byte character, so exact ids are not available. cache_prompt keeps the
        # re-tokenized text cheap; only tokens that tokenize differently are evaluated again.
        request = {
            "prompt": [*prompt_ids, generated] if generated else prompt_ids,
            "n_predict": min(n_predict, REQUEST_TOKENS),
            "stream": True,
            "cache_prompt": True,
            **self.sampling,
        }
        capped = n_predict > REQUEST_TOKENS
        chunks = 0
        async with self.client.stream("POST", "/completion", json=request) as response:
            if response.status_code != 200:
                body = (await response.aread()).decode(errors="replace")
                raise GenerationError(f"/completion failed: HTTP {response.status_code}: {body[:500]}")
            async for line in response.aiter_lines():
                if line.startswith("error:"):
                    raise GenerationError(f"/completion failed: {line[6:].strip()[:500]}")
                if not line.startswith("data:"):
                    continue  # blank separators and SSE comments (keep-alive pings)
                try:
                    chunk = json.loads(line[5:])
                except ValueError:
                    continue
                if "error" in chunk:
                    raise GenerationError(f"/completion failed: {json.dumps(chunk['error'])[:500]}")
                chunks += 1
                if not chunk.get("stop"):
                    yield chunk.get("content") or "", None
                    continue
                # A token limit only ends the response if it is the caller's; ours means go on.
                # Without stop_type, count chunks (a token ending mid-character sends none).
                stop_type = chunk.get("stop_type")
                at_limit = stop_type == "limit" if stop_type else chunks >= REQUEST_TOKENS - 8
                yield chunk.get("content") or "", "limit" if capped and at_limit else "end"
                return


class PlaceholderBackend:
    """Streams Lorem ipsum, whatever the prompt, when no model is available."""

    max_words = len(WORD_RE.findall(PLACEHOLDER_TEXT))

    def describe(self) -> str:
        return "placeholder text (no model)"

    async def start(self):
        pass

    async def close(self):
        pass

    async def stream(self, prompt: str, generated: str, n_predict: int) -> AsyncIterator[tuple[str, str | None]]:
        rest = PLACEHOLDER_TEXT[len(generated):] if PLACEHOLDER_TEXT.startswith(generated) else ""
        pieces = re.findall(r"\s*\S+", rest)
        for i, piece in enumerate(pieces[:n_predict]):
            await asyncio.sleep(PLACEHOLDER_DELAY_S)
            yield piece, "end" if i == len(pieces) - 1 else None
        if not pieces:
            yield "", "end"


Backend = LlamaBackend | PlaceholderBackend


class Session:
    """Per-connection generation state.

    `epoch` is chosen by the client and bumped on every rewind or new prompt; every message
    the server sends carries it, so the client can discard words that were already in flight.
    `words` holds the response so far: the first `sent` of them are with the client, the rest
    were generated ahead. `pending` is the start of a word that the model may still continue.
    """

    def __init__(self, ws: ServerConnection, backend: Backend):
        self.ws = ws
        self.backend = backend
        self.epoch = 0
        self.prompt: str | None = None
        self.words: list[str] = []
        self.sent = 0
        self.pending = ""
        self.done = False  # the model has finished: `words` is the whole response
        self.quota = 0  # words the client has asked for and not yet received
        self.asked = False  # the client has asked for words since the last reset
        self.end_sent = False  # the end of the response was sent since the last reset
        self.wake = asyncio.Event()
        self.producer: asyncio.Task | None = None

    # -- client messages ---------------------------------------------------------------

    def reset(self, epoch: int, keep: int):
        """Start over under `epoch`, keeping the first `keep` words the client already has."""
        self.stop_producer()
        self.epoch = epoch
        del self.words[max(0, min(keep, self.sent)):]
        self.sent = len(self.words)
        self.pending = ""
        self.done = False
        self.quota = 0
        self.asked = False
        self.end_sent = False

    def set_prompt(self, epoch: int, prompt: str, words: list[str]):
        self.reset(epoch, 0)
        self.prompt = prompt or None
        self.words = words if self.prompt else []
        self.sent = len(self.words)

    def request(self, epoch: int, count: int):
        if epoch != self.epoch or count <= 0:
            return
        self.quota = min(self.quota + count, MAX_QUOTA)
        self.asked = True
        self.wake.set()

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
        while self.epoch == epoch and self.wants_more():
            budget = self.backend.max_words - len(self.words)
            if budget <= 0:
                self.finish()
                break
            generated = "".join(self.words) + self.pending
            progressed = False  # the request produced any text
            try:
                stream = self.backend.stream(self.prompt, generated, budget)
                try:
                    async for text, stop in stream:
                        progressed = progressed or bool(text)
                        words, self.pending = split_words(self.pending + text, final=False)
                        self.words.extend(words)
                        # A request that hit its limit without producing anything has run out
                        # of context: that ends the response too.
                        if stop == "end" or (stop == "limit" and not progressed):
                            self.finish()
                        if words or self.done:
                            self.wake.set()
                        if stop or len(self.words) - self.sent >= LOOKAHEAD:
                            break
                finally:
                    await stream.aclose()  # closes the HTTP stream, so llama-server stops
            except GenerationError as e:
                print(f"generation failed: {e}", file=sys.stderr, flush=True)
                await self.send({"type": "error", "epoch": epoch, "message": str(e)})
                self.finish()  # stay quiet until the client rewinds or sets a new prompt
                self.wake.set()
                break
            except httpx.HTTPError as e:
                print(f"generation request broke off ({e!r}); retrying", file=sys.stderr, flush=True)
                await asyncio.sleep(RETRY_DELAY_S)
                continue
            if not progressed and not self.done:
                await asyncio.sleep(RETRY_DELAY_S)  # an empty stream: do not spin on it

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


def handle_message(session: Session, raw: str | bytes):
    """Apply one client message to the session.

    {"type": "prompt", "epoch": e, "text": p, "tokens": [...]}
        respond to prompt p under epoch e; `tokens` (optional) are words of the response the
        client already holds, e.g. after reconnecting, and generation continues after them
    {"type": "rewind", "epoch": e, "length": k}
        keep the first k words, cancel anything still owed and continue under epoch e; the
        words after k are generated afresh
    {"type": "generate", "epoch": e, "count": n}
        stream n more words (ignored if e is stale)

    The server replies with {"type": "token", "epoch", "index", "text"} per word,
    {"type": "end", "epoch", "length"} once the response is complete, and
    {"type": "error", "epoch", "message"} if generation failed.
    """
    try:
        msg = json.loads(raw)
    except ValueError:
        return
    if not isinstance(msg, dict) or not is_int(msg.get("epoch")):
        return

    kind = msg.get("type")
    if kind == "prompt" and isinstance(msg.get("text"), str):
        words = msg.get("tokens")
        if not (isinstance(words, list) and all(isinstance(w, str) for w in words)):
            words = []
        session.set_prompt(msg["epoch"], msg["text"].strip(), words)
    elif kind == "rewind" and is_int(msg.get("length")):
        session.reset(msg["epoch"], msg["length"])
    elif kind == "generate" and is_int(msg.get("count")):
        session.request(msg["epoch"], msg["count"])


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


def make_handler(backend: Backend):
    async def handle_client(ws: ServerConnection):
        peer = ws.remote_address
        print(f"client connected: {peer}", flush=True)
        session = Session(ws, backend)
        tasks = [asyncio.create_task(ping_loop(ws)), asyncio.create_task(deliver_loop(session))]
        try:
            async for raw in ws:
                handle_message(session, raw)
        except ConnectionClosed:
            pass
        finally:
            session.stop_producer()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            print(f"client disconnected: {peer}", flush=True)

    return handle_client


def make_backend() -> Backend:
    url = os.environ.get("LLAMA_SERVER_URL")
    if url:
        return LlamaBackend(url=url)
    model = find_model()
    if model:
        return LlamaBackend(model=model)
    print(f"warning: {missing_message()}; streaming placeholder text instead", file=sys.stderr, flush=True)
    return PlaceholderBackend()


async def serve_websocket():
    backend = make_backend()
    stop = asyncio.get_running_loop().create_future()
    if sys.platform != "win32":
        # A service manager stops us with SIGTERM: shut down cleanly so llama-server goes too.
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.cancel)
    loader = asyncio.create_task(backend.start())
    try:
        async with serve(make_handler(backend), WS_HOST, WS_PORT):
            print(f"websocket server listening on ws://{WS_HOST}:{WS_PORT}; generating with {backend.describe()}", flush=True)
            await stop
    except asyncio.CancelledError:
        pass
    finally:
        loader.cancel()
        await asyncio.gather(loader, return_exceptions=True)
        await backend.close()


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
