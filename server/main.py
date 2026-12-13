#!/usr/bin/env python3
"""LMSway server.

Usage:
    python ./main.py
        Start the websocket server on ws://localhost:8000. While a client is connected it
        receives a small JSON ping every second: {"type": "ping", "seq": <n>, "ts": <unix time>}.
        It also streams placeholder (Lorem ipsum) tokens on request; see handle_message().

    python ./main.py "<input string>"
        Generate a response from Qwen4-35B-A3B (Q4_K_M GGUF) on the local GPU via llama.cpp.

Optional environment variables (also read from the repo-root .env):
    SERVER_ADDRESS   interface the websocket server binds to (default localhost)
    PORT             websocket server port (default 8000)
    QWEN_REASONING   off | low (default) | high | xhigh   -- thinking effort
    QWEN_MAX_TOKENS  max tokens to generate (default 4096, or 32768 when thinking)
"""
import asyncio
import glob
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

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

# Placeholder output streamed to the client until the real model is wired into the websocket.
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
# Words, each keeping its leading space, so joining the tokens reproduces the text.
TOKENS = re.findall(r"\s*\S+", PLACEHOLDER_TEXT)
TOKEN_DELAY_S = 0.04  # pause between tokens so the text visibly streams
MAX_QUOTA = 64  # most tokens a client can have outstanding at once

SERVER_BIN = os.path.join(ROOT, "llama.cpp", "bin", "llama-server")
MODEL_GLOB = os.path.join(ROOT, "models", "Qwen4-35B-A3B-GGUF", "Qwen4-35B-A3B-Q4_K_M-00001-of-*.gguf")
LOG_FILE = os.path.join(ROOT, "llama-server.log")
CONTEXT_SIZE = 65536
LOAD_TIMEOUT_S = 900

# Recommended sampling settings from the model card.
SAMPLING = {
    "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0},
    "non_thinking": {"temperature": 0.8, "top_p": 0.90, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5},
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http(url: str, payload: dict | None = None, timeout: float = 5):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read() or b"{}")


def fail(msg: str):
    print(f"error: {msg}", file=sys.stderr)
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, errors="replace") as f:
            tail = f.readlines()[-20:]
        print(f"--- last lines of {LOG_FILE} ---\n" + "".join(tail), file=sys.stderr)
    sys.exit(1)


class TokenSession:
    """Per-connection state of the placeholder token stream.

    `epoch` is chosen by the client and bumped on every rewind; every message the server
    sends carries it, so the client can discard tokens that were already in flight when it
    rewound. `quota` is how many more tokens the client has asked for.
    """

    def __init__(self):
        self.epoch = 0
        self.pos = 0  # index of the next token to send
        self.quota = 0
        self.wake = asyncio.Event()


def is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def handle_message(session: TokenSession, raw: str | bytes):
    """Apply one client message to the session.

    {"type": "rewind", "epoch": e, "length": k}  continue from token k under epoch e,
                                                 cancelling anything still owed
    {"type": "generate", "epoch": e, "count": n} stream n more tokens (ignored if e is stale)
    """
    try:
        msg = json.loads(raw)
    except ValueError:
        return
    if not isinstance(msg, dict) or not is_int(msg.get("epoch")):
        return

    if msg.get("type") == "rewind" and is_int(msg.get("length")):
        session.epoch = msg["epoch"]
        session.pos = max(0, min(msg["length"], len(TOKENS)))
        session.quota = 0
    elif msg.get("type") == "generate" and is_int(msg.get("count")):
        if msg["epoch"] == session.epoch and msg["count"] > 0:
            session.quota = min(session.quota + msg["count"], MAX_QUOTA)
            session.wake.set()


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


async def stream_tokens(ws: ServerConnection, session: TokenSession):
    """Send placeholder tokens one at a time for as long as the client is owed some."""
    end_message = {"type": "end", "length": len(TOKENS)}
    try:
        while True:
            await session.wake.wait()
            if session.quota <= 0:
                session.wake.clear()
                continue

            epoch = session.epoch
            if session.pos >= len(TOKENS):
                session.quota = 0
                await ws.send(json.dumps({**end_message, "epoch": epoch}))
                continue

            index = session.pos
            session.pos += 1
            session.quota -= 1
            await ws.send(json.dumps({"type": "token", "epoch": epoch, "index": index, "text": TOKENS[index]}))
            if session.pos >= len(TOKENS) and session.epoch == epoch:
                # That was the last token: tell the client now instead of on its next request.
                session.quota = 0
                await ws.send(json.dumps({**end_message, "epoch": epoch}))
            await asyncio.sleep(TOKEN_DELAY_S)
    except ConnectionClosed:
        pass


async def handle_client(ws: ServerConnection):
    peer = ws.remote_address
    print(f"client connected: {peer}", flush=True)
    session = TokenSession()
    tasks = [asyncio.create_task(ping_loop(ws)), asyncio.create_task(stream_tokens(ws, session))]
    try:
        async for raw in ws:
            handle_message(session, raw)
    except ConnectionClosed:
        pass
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        print(f"client disconnected: {peer}", flush=True)


async def serve_websocket():
    async with serve(handle_client, WS_HOST, WS_PORT) as server:
        print(f"websocket server listening on ws://{WS_HOST}:{WS_PORT}", flush=True)
        await server.serve_forever()


def generate(prompt: str):
    shards = sorted(glob.glob(MODEL_GLOB))
    if not shards:
        fail(f"model not found (expected {MODEL_GLOB})")
    if not os.path.exists(SERVER_BIN):
        fail(f"llama-server not found at {SERVER_BIN}")

    effort = os.environ.get("QWEN_REASONING", "low").lower()
    thinking = effort != "off"
    max_tokens = int(os.environ.get("QWEN_MAX_TOKENS", 32768 if thinking else 4096))

    port = free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        SERVER_BIN,
        "-m", shards[0],          # llama.cpp picks up the remaining shards automatically
        "-ngl", "999",            # offload every layer to the GPU
        "-c", str(CONTEXT_SIZE),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]

    with open(LOG_FILE, "w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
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
            "max_tokens": max_tokens,
            # llama-server injects enable_thinking=true by default; the template rejects that
            # alongside reasoning_effort=off, so always send both consistently.
            "chat_template_kwargs": {"reasoning_effort": effort, "enable_thinking": thinking},
            **SAMPLING["thinking" if thinking else "non_thinking"],
        }
        try:
            result = http(f"{base}/v1/chat/completions", request, timeout=3600)
        except urllib.error.HTTPError as e:
            fail(f"generation request failed: HTTP {e.code}: {e.read().decode(errors='replace')}")

        print(result["choices"][0]["message"].get("content", "").strip())
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()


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
