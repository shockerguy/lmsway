#!/usr/bin/env python3
"""LMSway server.

Usage:
    python ./main.py
        Start the websocket server on ws://localhost:8000. While a client is connected it
        receives a small JSON ping every second: {"type": "ping", "seq": <n>, "ts": <unix time>}.

    python ./main.py "<input string>"
        Generate a response from Qwen4-35B-A3B (Q4_K_M GGUF) on the local GPU via llama.cpp.

Optional environment variables:
    SERVER_ADRRESS   interface the websocket server binds to (default localhost)
    QWEN_REASONING   off | low (default) | high | xhigh   -- thinking effort
    QWEN_MAX_TOKENS  max tokens to generate (default 4096, or 32768 when thinking)
"""
import asyncio
import glob
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from dotenv import load_dotenv

load_dotenv(dotenv_path="../.env")

WS_HOST = os.environ.get("SERVER_ADDRESS", "localhost")
WS_PORT = os.environ.get("PORT", 8000)
PING_INTERVAL_S = 1.0

ROOT = os.path.dirname(os.path.abspath(__file__))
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


async def ping_client(ws: ServerConnection):
    """Send a small ping message every second until the client disconnects."""
    peer = ws.remote_address
    print(f"client connected: {peer}", flush=True)
    seq = 0
    try:
        while True:
            seq += 1
            await ws.send(json.dumps({"type": "ping", "seq": seq, "ts": time.time()}))
            await asyncio.sleep(PING_INTERVAL_S)
    except ConnectionClosed:
        pass
    finally:
        print(f"client disconnected: {peer}", flush=True)


async def serve_websocket():
    async with serve(ping_client, WS_HOST, WS_PORT) as server:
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
