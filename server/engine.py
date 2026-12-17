"""In-process inference: libllama contexts that capture residual activations and take steering.

A Runtime owns the model; each websocket session gets its own Context from it, because a
control vector applies to a whole llama_context. Everything that touches libllama runs on the
runtime's single worker thread (Runtime.run), so decodes from different sessions never overlap
and a cancelled coroutine never leaves a context half-updated: each worker call is complete.

A Context keeps its memory (KV cache, and recurrent state for hybrid models) equal to a token
list it is given with sync(). For every token it decodes it also captures the hidden state
`l_out-{layer}` (the residual stream after that layer) with libllama's graph evaluation
callback, and keeps it with the active steering vector taken back out, so the cached rows do
not depend on what steering was on when they were computed.

Steering semantics: a steering vector is added at the output of `layer` for every token decoded
while it is set. Tokens decoded before it was set keep their unsteered state, so setting it
re-decodes only the last token (its logits then predict the next token under steering), and
changing or clearing it re-decodes everything from the first token decoded under the old one.
After a clear the memory is therefore exactly what it would have been without steering.

FakeRuntime has the same interface without libllama: it backs the placeholder mode (no model
installed) and the unit tests.
"""
from __future__ import annotations

import asyncio
import ctypes
import hashlib
import json
import math
import os
import pickle
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from reference_passages import REFERENCE_PASSAGES

# Positions between memory checkpoints of models whose memory cannot simply be truncated
# (hybrid and recurrent models, sliding-window attention). Rolling back restores the newest
# checkpoint at or before the target and re-decodes from there.
CHECKPOINT_INTERVAL = 32
MAX_CHECKPOINT_BYTES = 256 << 20
PENALTY_LAST_N = 64  # llama-server's default window for repetition penalties



class GenerationError(Exception):
    """Generation cannot go on; the message is shown to the client."""


@dataclass
class Sampling:
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    repeat_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    greedy: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "Sampling":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def common_prefix(a: list, b: list) -> int:
    n = min(len(a), len(b))
    # Called for every generated token with the whole context: usually one list is a prefix
    # of the other, which a slice comparison (in C) settles without a Python loop. Otherwise
    # halve the range until the first difference is found.
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n  # a[:lo] == b[:lo], a[:hi] != b[:hi]
    while hi - lo > 64:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    while a[lo] == b[lo]:
        lo += 1
    return lo


def log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    x = x - x.max()
    return x - math.log(np.exp(x).sum())


class Context:
    """Memory, activation cache and steering of one sequence. Call only on the worker thread.

    Subclasses provide the primitives: _decode, _remove_from, _clear, _save_checkpoint,
    _load_checkpoint, _apply_cvec, _logits_at, _sample.
    """

    checkpoints_needed = False

    def __init__(self, n_ctx: int, n_batch: int, n_embd: int, layer: int):
        self.n_ctx = n_ctx
        self.n_batch = n_batch
        self.n_embd = n_embd
        self.layer = layer
        self.tokens: list[int] = []  # what the memory holds, position by position
        # Activation per token in `tokens`: the first len(tokens) rows of a buffer that grows.
        self._rows = np.zeros((256, n_embd), dtype=np.float32)
        self.checkpoints: list[tuple[int, bytes]] = []  # (position, partial state) ascending
        self.cvec: np.ndarray | None = None  # steering vector in effect, or None
        self.cvec_wanted: np.ndarray | None = None  # applied at the next sync
        self.steered_from: int | None = None  # first position decoded under `cvec`
        self.logits_pos = -1  # position whose logits are current, or -1
        self.decoded = 0  # tokens decoded in total (tests and logs)
        self.keep_checkpoint_at: int | None = None  # the prompt's end: never evicted

    # -- primitives ------------------------------------------------------------------

    def _decode(self, tokens: list[int], start: int, outputs: str) -> np.ndarray:
        """Decode `tokens` at positions start.. and return their captured activations.

        outputs: "last" computes logits for the last token, "all" for every one.
        """
        raise NotImplementedError

    def _remove_from(self, pos: int) -> bool:
        """Drop positions >= pos from memory; False if the memory cannot do that."""
        raise NotImplementedError

    def _clear(self):
        raise NotImplementedError

    def _save_checkpoint(self) -> bytes:
        raise NotImplementedError

    def _load_checkpoint(self, blob: bytes) -> bool:
        raise NotImplementedError

    def _apply_cvec(self, vec: np.ndarray | None):
        raise NotImplementedError

    def _logits_at(self, i: int) -> np.ndarray:
        """Logits of output i of the last decode (-1: the last output)."""
        raise NotImplementedError

    def _sample(self, history: list[int], sampling: Sampling) -> int:
        raise NotImplementedError

    def close(self):
        pass

    # -- memory ----------------------------------------------------------------------

    def _truncate(self, n: int):
        """Make the memory hold the first n tokens, or fewer (re-decoded by the caller)."""
        if n >= len(self.tokens):
            return
        if self._remove_from(n):
            keep = n
        else:
            keep = 0
            for pos, blob in reversed(self.checkpoints):
                if pos <= n and self._load_checkpoint(blob) and self._remove_from(pos):
                    keep = pos
                    break
            if keep == 0:
                self._clear()
        del self.tokens[keep:]
        self.checkpoints = [(p, b) for p, b in self.checkpoints if p <= keep]
        if self.steered_from is not None and self.steered_from >= keep:
            self.steered_from = None
        self.logits_pos = -1

    def _maybe_checkpoint(self, force: bool = False):
        if not self.checkpoints_needed or not self.tokens:
            return
        pos = len(self.tokens)
        last = self.checkpoints[-1][0] if self.checkpoints else 0
        if not force and pos - last < CHECKPOINT_INTERVAL:
            return
        if self.checkpoints and last == pos:
            return
        self.checkpoints.append((pos, self._save_checkpoint()))
        # Over budget: drop the oldest, except the one at the end of the prompt.
        while sum(len(b) for _, b in self.checkpoints) > MAX_CHECKPOINT_BYTES and len(self.checkpoints) > 2:
            for i, (p, _) in enumerate(self.checkpoints):
                if p != self.keep_checkpoint_at:
                    del self.checkpoints[i]
                    break

    def set_layer(self, layer: int):
        """Capture and steer at another layer; forgets everything decoded."""
        self.layer = layer
        self.cvec = self.cvec_wanted = None
        self._apply_cvec(None)
        self._clear()
        self._reset_memory()

    def _reset_memory(self):
        """Forget everything decoded (the caller clears the memory itself)."""
        self.tokens = []
        self.checkpoints = []
        self.logits_pos = -1
        self.steered_from = None

    def _append_rows(self, start: int, rows: np.ndarray):
        if self.cvec is not None:
            rows = rows - self.cvec  # the capture includes the vector added at this layer
        end = start + len(rows)
        if end > len(self._rows):
            grown = np.zeros((max(end, 2 * len(self._rows)), self.n_embd), dtype=np.float32)
            grown[:start] = self._rows[:start]
            self._rows = grown
        self._rows[start:end] = rows

    def _decode_run(self, ids: list[int], end: int, mark: int | None, outputs: str = "last"):
        """Decode ids[len(tokens):end] in chunks that also end at `mark` and at n_batch multiples."""
        while len(self.tokens) < end:
            start = len(self.tokens)
            stop = min(end, (start // self.n_batch + 1) * self.n_batch)
            if mark is not None and start < mark < stop:
                stop = mark
            if self.checkpoints_needed:
                # End chunks where checkpoints are due, so they are never further apart.
                due = (self.checkpoints[-1][0] if self.checkpoints else 0) + CHECKPOINT_INTERVAL
                if start < due < stop:
                    stop = due
            if self.cvec is not None and self.steered_from is None:
                self.steered_from = start
            chunk = ids[start:stop]
            rows = self._decode(chunk, start, outputs)
            self.decoded += len(chunk)
            self._append_rows(start, rows)
            self.tokens.extend(chunk)
            self.logits_pos = len(self.tokens) - 1
            self._maybe_checkpoint(force=stop == mark)

    def _switch_cvec(self, cut: int | None):
        """Apply cvec_wanted, after rolling the memory back to `cut` if given.

        Everything before `cut` was decoded without steering. A memory that can only roll back
        to a checkpoint before `cut` decodes up to it again unsteered, so steering still starts
        exactly at `cut`."""
        if cut is not None:
            before = list(self.tokens)
            self._truncate(cut)
            if len(self.tokens) < cut:
                self.cvec = None
                self._apply_cvec(None)
                self.steered_from = None
                self._decode_run(before, cut, self.keep_checkpoint_at)
        self.cvec = None if self.cvec_wanted is None else self.cvec_wanted.copy()
        self._apply_cvec(self.cvec)
        self.steered_from = None

    def _cvec_changed(self) -> bool:
        if self.cvec is None or self.cvec_wanted is None:
            return self.cvec is not self.cvec_wanted
        return not np.array_equal(self.cvec, self.cvec_wanted)

    def sync(self, ids: list[int], need_logits: bool = True, mark: int | None = None):
        """Make the memory hold exactly `ids` under the wanted steering vector.

        Keeps the longest common prefix, rolls back to it (seq_rm, or a checkpoint for
        memories that cannot be truncated) and decodes the rest. With need_logits, the logits
        of the last token are current afterwards. `mark` (the end of the prompt) is where a
        chunk boundary and a checkpoint are always placed.
        """
        if len(ids) > self.n_ctx:
            raise GenerationError(f"the context is full ({len(ids)} > {self.n_ctx} tokens)")
        if mark is not None:
            self.keep_checkpoint_at = mark
        if self._cvec_changed():
            # Everything decoded under the old vector goes; when steering starts, at least the
            # last token is decoded again so that its logits (the next token) are steered.
            cut = self.steered_from
            if self.cvec_wanted is not None and self.tokens:
                cut = min(cut if cut is not None else len(self.tokens), len(self.tokens) - 1)
            self._switch_cvec(cut)
        keep = common_prefix(self.tokens, ids)
        if need_logits and ids and keep == len(ids) and self.logits_pos != len(ids) - 1:
            keep = len(ids) - 1
        self._truncate(keep)
        self._decode_run(ids, len(ids), mark)

    def recompute(self, ids: list[int], mark: int | None = None):
        """Decode `ids` from scratch with a fixed chunking, so that the same ids under the same
        steering (started at the same position) always give bit-identical logits, whatever was
        decoded before. Steering starts where sync() would have it: at the first position
        decoded under the current vector, or at the last token if it was just set."""
        want = self.cvec_wanted
        steer_at = None
        if want is not None and ids:
            steer_at = len(ids) - 1
            if not self._cvec_changed() and self.steered_from is not None:
                steer_at = min(self.steered_from, steer_at)
        self._clear()
        self._reset_memory()
        self.cvec = None
        self._apply_cvec(None)
        if steer_at is None:
            self._decode_run(ids, len(ids), mark)
            return
        self._decode_run(ids, steer_at, mark)
        self.cvec = want.copy()
        self._apply_cvec(self.cvec)
        self._decode_run(ids, len(ids), mark)

    def set_cvec(self, vec: np.ndarray | None):
        """The steering vector (added at `layer`) from the next sync on; None clears it."""
        self.cvec_wanted = None if vec is None else np.asarray(vec, dtype=np.float32).copy()

    def activations(self) -> np.ndarray:
        """Activation rows for the tokens in memory, without any steering vector."""
        return self._rows[:len(self.tokens)].copy()

    def logits(self) -> np.ndarray:
        if self.logits_pos != len(self.tokens) - 1 or not self.tokens:
            raise GenerationError("no logits for the current position")
        return self._logits_at(-1).copy()

    def sample(self, history: list[int], sampling: Sampling) -> int:
        if self.logits_pos != len(self.tokens) - 1 or not self.tokens:
            raise GenerationError("no logits for the current position")
        return self._sample(history, sampling)

    def next_logprobs(self, ids: list[int], start: int) -> np.ndarray:
        """Log-softmax of the model's prediction for each of ids[start:] (teacher forcing): row
        i is the distribution that ids[start + i] was drawn from.

        Decodes from scratch with logits for every position, with the wanted steering vector
        added at every position (as a llama.cpp control vector would be)."""
        if self._cvec_changed():
            self.cvec = None if self.cvec_wanted is None else self.cvec_wanted.copy()
            self._apply_cvec(self.cvec)
        self._clear()
        self._reset_memory()
        out = []
        pos = 0
        while pos < len(ids) - 1:
            stop = min(len(ids) - 1, pos + self.n_batch)
            chunk = ids[pos:stop]
            rows = self._decode(chunk, pos, "all")
            self._append_rows(pos, rows)
            self.tokens.extend(chunk)
            for i in range(len(chunk)):
                if pos + i + 1 >= start:
                    out.append(log_softmax(self._logits_at(i)).astype(np.float32))
            pos = stop
        self.steered_from = 0 if self.cvec is not None and self.tokens else None
        self.logits_pos = -1
        return np.array(out)

    def score(self, ids: list[int], start: int) -> np.ndarray:
        """Log-probability of each of ids[start:] given the tokens before it."""
        lp = self.next_logprobs(ids, start)
        return lp[np.arange(len(lp)), ids[start:]]


# ---------------------------------------------------------------------------------------
# libllama


class LlamaContext(Context):
    def __init__(self, runtime: "LlamaRuntime", n_ctx: int):
        lib = runtime.lib
        params = lib.llama_context_default_params()
        params.n_ctx = n_ctx
        params.n_batch = params.n_ubatch = runtime.n_batch
        params.n_threads = params.n_threads_batch = runtime.n_threads
        params.no_perf = True
        self._capture: list[np.ndarray] = []
        self._target = b""
        self._callback = lib_eval_callback(lib, self)  # referenced for the context's lifetime
        params.cb_eval = self._callback
        ctx = lib.llama_init_from_model(runtime.model, params)
        if not ctx:
            raise GenerationError("could not create a llama.cpp context (out of memory?)")
        super().__init__(lib.llama_n_ctx(ctx), runtime.n_batch, runtime.n_embd, runtime.layer)
        self.lib = lib
        self.runtime = runtime
        self.ctx = ctx
        self.mem = lib.llama_get_memory(ctx)
        self.batch = lib.llama_batch_ext_init(ctx)
        self.n_vocab = runtime.n_vocab
        self.checkpoints_needed = runtime.needs_checkpoints
        self.set_layer(self.layer)

    def set_layer(self, layer: int):
        self._target = f"l_out-{layer}".encode()
        super().set_layer(layer)

    def close(self):
        if self.ctx:
            self.lib.llama_batch_ext_free(self.batch)
            self.lib.llama_free(self.ctx)
            self.ctx = None

    def _decode(self, tokens, start, outputs):
        lib = self.lib
        lib.llama_batch_ext_clear(self.batch)
        pos = ctypes.c_int32()
        for i, t in enumerate(tokens):
            idx = lib.llama_batch_ext_add_token(self.batch, 0, t)
            if idx != i:
                raise GenerationError(f"llama_batch_ext_add_token failed ({idx})")
            pos.value = start + i
            lib.llama_batch_ext_set_pos(self.batch, i, ctypes.byref(pos))
            lib.llama_batch_ext_set_output_logits(self.batch, i, outputs == "all" or i == len(tokens) - 1)
        self._capture = []
        ret = lib.llama_process(self.ctx, 1, self.batch)
        if ret != 0:
            # Fatal errors leave processed ubatches in memory; start that sequence over.
            self._clear()
            self._reset_memory()
            raise GenerationError(f"llama_process failed with code {ret}")
        rows = np.concatenate(self._capture) if self._capture else np.zeros((0, self.n_embd), np.float32)
        if len(rows) != len(tokens):
            raise GenerationError(f"captured {len(rows)} activations of {self._target.decode()} for {len(tokens)} tokens")
        return rows

    def _remove_from(self, pos):
        return self.lib.llama_memory_seq_rm(self.mem, 0, pos, -1)

    def _clear(self):
        self.lib.llama_memory_clear(self.mem, True)

    def _save_checkpoint(self):
        lib = self.lib
        size = lib.llama_state_seq_get_size_ext(self.ctx, 0, 1)
        buf = (ctypes.c_uint8 * size)()
        n = lib.llama_state_seq_get_data_ext(self.ctx, buf, size, 0, 1)
        return bytes(buf[:n])

    def _load_checkpoint(self, blob):
        buf = (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob)
        return self.lib.llama_state_seq_set_data_ext(self.ctx, buf, len(blob), 0, 1) > 0

    def _apply_cvec(self, vec):
        lib = self.lib
        if vec is None:
            ret = lib.llama_set_adapter_cvec(self.ctx, None, 0, self.n_embd, self.layer, self.layer)
        else:
            # The buffer holds one row per layer starting at layer 1.
            data = np.zeros((self.runtime.n_layer, self.n_embd), dtype=np.float32)
            data[self.layer - 1] = vec
            ret = lib.llama_set_adapter_cvec(
                self.ctx, data.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), data.size,
                self.n_embd, self.layer, self.layer,
            )
        if ret != 0:
            raise GenerationError(f"llama_set_adapter_cvec failed ({ret})")

    def _logits_at(self, i):
        ptr = self.lib.llama_get_logits_ith(self.ctx, i)
        if not ptr:
            raise GenerationError("llama_get_logits_ith returned no logits")
        return np.ctypeslib.as_array(ptr, shape=(self.n_vocab,))

    def _sample(self, history, sampling):
        lib = self.lib
        chain = lib.llama_sampler_chain_init(lib.llama_sampler_chain_default_params())
        try:
            add = lambda s: lib.llama_sampler_chain_add(chain, s)  # noqa: E731
            if sampling.greedy:
                add(lib.llama_sampler_init_greedy())
            else:
                if sampling.repeat_penalty != 1.0 or sampling.presence_penalty or sampling.frequency_penalty:
                    add(lib.llama_sampler_init_penalties(
                        self.n_vocab, PENALTY_LAST_N, sampling.repeat_penalty,
                        sampling.frequency_penalty, sampling.presence_penalty,
                    ))
                    for t in history[-PENALTY_LAST_N:]:
                        lib.llama_sampler_accept(chain, t)
                add(lib.llama_sampler_init_top_k(sampling.top_k))
                add(lib.llama_sampler_init_top_p(sampling.top_p, 1))
                add(lib.llama_sampler_init_min_p(sampling.min_p, 1))
                add(lib.llama_sampler_init_temp(sampling.temperature))
                # A fresh chain per token, so a fresh seed too (a reset would replay one).
                add(lib.llama_sampler_init_dist(random.getrandbits(31)))
            return lib.llama_sampler_sample(chain, self.ctx, -1)
        finally:
            lib.llama_sampler_free(chain)


def lib_eval_callback(lib, owner: LlamaContext):
    """The graph evaluation callback: observe only l_out-{layer} and copy it out."""
    from llama_ffi import EVAL_CALLBACK, GGML_TYPE_F32, ggml_tensor_head

    def callback(t, ask, _user_data):
        if lib.ggml_get_name(t) != owner._target:
            return not ask  # not observed (ask) / keep computing (observe)
        if ask:
            return True
        head = ctypes.cast(t, ctypes.POINTER(ggml_tensor_head)).contents
        n_embd = head.ne[0]
        n = lib.ggml_nelements(t)
        if head.type != GGML_TYPE_F32 or not lib.ggml_is_contiguous(t) or n_embd != owner.n_embd:
            return True  # an unexpected shape: _decode reports the missing rows
        rows = np.empty((n // n_embd, n_embd), dtype=np.float32)
        lib.ggml_backend_tensor_get(t, rows.ctypes.data, 0, n * 4)
        owner._capture.append(rows)
        return True

    return EVAL_CALLBACK(callback)


@dataclass(frozen=True)
class Reference:
    """Ordinary text at one layer: what a steering vector is measured from (Runtime.reference)."""

    mean: np.ndarray  # mean activation of the reference replies, each reply weighing the same
    norm: float  # median residual norm over their tokens: the unit of steering strength


class Runtime:
    """Shared by every session: the model, its tokenizer and the worker thread."""

    n_embd: int
    n_layer: int
    layer: int
    baseline_norm: float  # median residual norm at the steering layer (its Reference.norm)
    steer_norm: float  # steering vector length at alpha 1 (see calibration.calibrate_strength)
    max_words: int
    reference_passages: tuple[tuple[str, str], ...] = REFERENCE_PASSAGES  # (prompt, reply)

    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="llama")
        self.ready = asyncio.Event()
        self.error: str | None = None
        self.prompt_cache: dict[str, list[int]] = {}
        self.contexts = 0
        self.max_contexts = int(os.environ.get("LLM_MAX_SESSIONS") or 4)
        self.layer_steer_norms: dict[int, float] = {}  # steer_norm at layers other than `layer`
        self.references: dict[int, Reference] = {}  # by layer

    async def run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.executor, fn, *args)

    async def wait_ready(self):
        await self.ready.wait()
        if self.error:
            raise GenerationError(self.error)

    async def new_context(self) -> Context:
        await self.wait_ready()
        if self.contexts >= self.max_contexts:
            raise GenerationError(f"too many sessions (LLM_MAX_SESSIONS={self.max_contexts})")
        ctx = await self.run(self._new_context)
        self.contexts += 1
        return ctx

    async def free_context(self, ctx: Context):
        self.contexts -= 1
        await self.run(ctx.close)

    def _new_context(self) -> Context:
        raise NotImplementedError

    def describe(self) -> str:
        raise NotImplementedError

    async def start(self):
        try:
            await self.run(self._load)
        except Exception as e:  # noqa: BLE001 - reported to clients
            self.error = str(e) or type(e).__name__
        self.ready.set()

    def _load(self):
        pass

    async def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)

    # Tokenizer (thread-safe, so callable from the event loop).
    def tokenize(self, text: str) -> list[int]:
        raise NotImplementedError

    def piece(self, token: int) -> bytes:
        raise NotImplementedError

    def is_eog(self, token: int) -> bool:
        raise NotImplementedError

    def token_text(self, token: int) -> str:
        return self.piece(token).decode("utf-8", "replace")

    def prompt_ids(self, prompt: str) -> list[int]:
        if prompt not in self.prompt_cache:
            if len(self.prompt_cache) > 256:
                self.prompt_cache.clear()
            self.prompt_cache[prompt] = self._prompt_ids(prompt)
        return self.prompt_cache[prompt]

    def _prompt_ids(self, prompt: str) -> list[int]:
        raise NotImplementedError

    def reference(self, ctx: Context) -> Reference:
        """The reference passages' activations at ctx.layer, unsteered.

        Each reply is decoded as the response to its prompt, as a response in the app is, and
        only its tokens count. The first time a layer is asked for this decodes the passages in
        `ctx`, replacing what it held: call it on the worker thread, before syncing ctx to
        anything else."""
        ref = self.references.get(ctx.layer)
        if ref is None:
            means, norms = [], []
            ctx.set_cvec(None)
            for prompt, reply in self.reference_passages:
                prompt_ids = self.prompt_ids(prompt)
                ctx.sync(prompt_ids + self.tokenize(reply), need_logits=False, mark=len(prompt_ids))
                rows = ctx.activations()[len(prompt_ids):]
                means.append(rows.astype(np.float64).mean(axis=0))
                norms.append(np.linalg.norm(rows, axis=1))
            ref = Reference(np.mean(means, axis=0).astype(np.float32),
                            float(statistics.median(np.concatenate(norms).tolist())))
            self.references[ctx.layer] = ref
        return ref


    def steer_norm_at(self, ctx: Context) -> float:
        """steer_norm for steering at ctx.layer. It was calibrated at `layer` only; another
        layer keeps the same multiple of its own median residual norm. Measuring that decodes
        the reference passages in `ctx`, so call it on the worker thread, right after set_layer."""
        if ctx.layer == self.layer:
            return self.steer_norm
        if ctx.layer not in self.layer_steer_norms:
            self.layer_steer_norms[ctx.layer] = self.steer_norm * self.reference(ctx).norm / self.baseline_norm
        return self.layer_steer_norms[ctx.layer]


def _generation_extension():
    """{% generation %}...{% endgeneration %}, which transformers uses to mark assistant text
    for training masks: here it renders its body unchanged."""
    from jinja2.ext import Extension

    class GenerationExtension(Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            from jinja2 import nodes
            return nodes.Scope(body, lineno=lineno)

    return GenerationExtension


def render_template(template: str, messages: list[dict], **kwargs) -> str:
    """Render a Hugging Face chat template the way transformers does."""
    from jinja2 import TemplateError
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise GenerationError(f"chat template error: {message}")

    def tojson(value, indent=None, ensure_ascii=False, separators=None, sort_keys=False):
        return json.dumps(value, indent=indent, ensure_ascii=ensure_ascii, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols, _generation_extension()],
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: time.strftime(fmt)
    try:
        return env.from_string(template).render(messages=messages, **kwargs)
    except TemplateError as e:
        raise GenerationError(f"chat template error: {e}") from e


class LlamaRuntime(Runtime):
    def __init__(self, lib_dir: str, model_path: str, gpu_layers: int, session_ctx: int,
                 sampling: Sampling, template_kwargs: dict, max_words: int, layer: int | None = None):
        super().__init__()
        self.lib_dir = lib_dir
        self.model_path = model_path
        self.gpu_layers = gpu_layers
        self.session_ctx = session_ctx
        self.sampling = sampling
        self.template_kwargs = template_kwargs
        self.max_words = max_words
        self.requested_layer = layer
        self.n_batch = int(os.environ.get("LLM_BATCH") or 512)
        self.n_threads = os.cpu_count() or 4

    def describe(self) -> str:
        return f"libllama in-process ({os.path.basename(self.model_path)})"

    def _load(self):
        from llama_ffi import LOG_CALLBACK, Lib

        lib = Lib(self.lib_dir)
        self.lib = lib
        lib.llama_backend_init()
        lib.ggml_backend_load_all_from_path(self.lib_dir.encode())
        if not os.environ.get("LLM_VERBOSE"):
            self._log_cb = LOG_CALLBACK(lambda level, text, _ud: None)
            lib.llama_log_set(self._log_cb, None)
        params = lib.llama_model_default_params()
        params.n_gpu_layers = self.gpu_layers
        model = lib.llama_model_load_from_file(self.model_path.encode(), params)
        if not model:
            raise GenerationError(f"could not load {self.model_path}")
        self.model = model
        self.vocab = lib.llama_model_get_vocab(model)
        self.n_vocab = lib.llama_vocab_n_tokens(self.vocab)
        self.n_embd = lib.llama_model_n_embd(model)
        self.n_layer = lib.llama_model_n_layer(model)
        self.needs_checkpoints = bool(
            lib.llama_model_is_hybrid(model) or lib.llama_model_is_recurrent(model)
            or lib.llama_model_n_layer_swa(model) > 0
        )
        default = self.n_layer // 2
        self.layer = max(1, min(self.n_layer - 1, self.requested_layer or default))
        template = lib.llama_model_chat_template(model, None)
        self.template = template.decode() if template else None
        self.bos_text = self.token_text_special(lib.llama_vocab_bos(self.vocab))
        self.eos_text = self.token_text_special(lib.llama_vocab_eos(self.vocab))
        ctx = self._new_context()
        try:
            self.baseline_norm = self.reference(ctx).norm
            fixed = os.environ.get("STEER_NORM")
            if fixed:
                self.steer_norm = float(fixed) * self.baseline_norm
            else:
                from calibration import calibrate_strength
                self.steer_norm = calibrate_strength(self, ctx, self.baseline_norm)
        finally:
            ctx.close()

    def _new_context(self) -> Context:
        return LlamaContext(self, self.session_ctx)

    def new_layer_context(self, layer: int) -> LlamaContext:
        """For the layer sweep: a context steering and capturing at `layer`."""
        ctx = LlamaContext(self, self.session_ctx)
        ctx.set_layer(layer)
        return ctx

    def tokenize(self, text: str, special: bool = False) -> list[int]:
        data = text.encode()
        cap = len(data) + 16
        out = (ctypes.c_int32 * cap)()
        n = self.lib.llama_tokenize(self.vocab, data, len(data), out, cap, special, special)
        if n < 0:
            raise GenerationError("tokenization failed")
        return list(out[:n])

    def token_text_special(self, token: int) -> str:
        if token < 0:
            return ""
        return self._piece(token, True).decode("utf-8", "replace")

    def _piece(self, token: int, special: bool) -> bytes:
        buf = ctypes.create_string_buffer(256)
        n = self.lib.llama_token_to_piece(self.vocab, token, buf, 256, 0, special)
        if n < 0:
            buf = ctypes.create_string_buffer(-n)
            n = self.lib.llama_token_to_piece(self.vocab, token, buf, -n, 0, special)
        return buf.raw[:n]

    def piece(self, token: int) -> bytes:
        return self._piece(token, False)

    def is_eog(self, token: int) -> bool:
        return self.lib.llama_vocab_is_eog(self.vocab, token)

    def _prompt_ids(self, prompt: str) -> list[int]:
        messages = [{"role": "user", "content": prompt}]
        if self.template:
            text = render_template(
                self.template, messages, add_generation_prompt=True,
                bos_token=self.bos_text, eos_token=self.eos_text, **self.template_kwargs,
            )
        else:
            text = f"{prompt}\n"
        ids = self.tokenize(text, special=True)
        if self.lib.llama_vocab_get_add_bos(self.vocab):
            bos = self.lib.llama_vocab_bos(self.vocab)
            if not ids or ids[0] != bos:
                ids = [bos, *ids]
        # A template that writes the BOS token itself gets a second one when the model also
        # asks for one; a doubled BOS hurts small models.
        if len(ids) >= 2 and ids[0] == ids[1]:
            ids = ids[1:]
        return ids


# ---------------------------------------------------------------------------------------
# Without a model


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
FAKE_EOG = 256  # tokens 0..255 are bytes


def _hash_vec(key: bytes, n: int) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32)


class FakeContext(Context):
    """A deterministic stand-in for a model, with byte tokens.

    The "activation" of a position depends on every token up to it, and the logits on the
    activations (with steering) of every position in memory, so a memory that was not rolled
    back or re-decoded correctly shows up as different numbers. With truncatable=False it
    behaves like a hybrid model: its "recurrent state" (rs_pos) can only be rolled back by
    loading a checkpoint.
    """

    def __init__(self, runtime: "FakeRuntime", truncatable: bool = True):
        super().__init__(runtime.session_ctx, runtime.n_batch, runtime.n_embd, runtime.layer)
        self.runtime = runtime
        self.truncatable = truncatable
        self.checkpoints_needed = not truncatable
        self.mem: list[tuple[int, np.ndarray]] = []  # (token, activation with steering)
        self.rs_pos = 0  # how many positions the "recurrent state" has consumed
        self.last: list[np.ndarray] = []  # logits of the last decode's outputs
        self._applied: np.ndarray | None = None

    def _decode(self, tokens, start, outputs):
        if len(self.mem) != start or self.rs_pos != start:
            raise GenerationError(f"decode at {start} but memory holds {len(self.mem)}/{self.rs_pos}")
        rows = []
        for t in tokens:
            history = bytes(min(x, 255) for x, _ in self.mem) + bytes([min(t, 255)])
            row = _hash_vec(history, self.n_embd)
            if self._applied is not None:
                row = row + self._applied
            self.mem.append((t, row))
            rows.append(row)
        self.rs_pos = len(self.mem)
        n_out = len(tokens) if outputs == "all" else 1
        acc = np.cumsum(np.array([r for _, r in self.mem], dtype=np.float64), axis=0)
        self.last = [
            (self.runtime.unembed @ acc[k] / math.sqrt(k + 1)).astype(np.float32)
            for k in range(len(self.mem) - n_out, len(self.mem))
        ]
        if self.runtime.delay:
            time.sleep(self.runtime.delay * len(tokens))
        return np.array(rows, dtype=np.float32)

    def _remove_from(self, pos):
        if not self.truncatable and pos < self.rs_pos:
            return False
        del self.mem[pos:]
        self.rs_pos = min(self.rs_pos, pos)
        return True

    def _clear(self):
        self.mem = []
        self.rs_pos = 0

    def _save_checkpoint(self):
        return pickle.dumps((len(self.mem), self.mem))

    def _load_checkpoint(self, blob):
        pos, saved = pickle.loads(blob)
        self.mem = saved + self.mem[pos:]  # like a partial state: the tail stays until removed
        self.rs_pos = pos
        return True

    def _apply_cvec(self, vec):
        self._applied = None if vec is None else vec.astype(np.float32)

    def _logits_at(self, i):
        return self.last[i]

    def _sample(self, history, sampling):
        out = bytes(t for t in self.tokens[self.runtime.prompt_len_hint(self.tokens):] if t < 256)
        target = PLACEHOLDER_TEXT.encode()
        if target.startswith(out) and len(out) < len(target):
            return target[len(out)]
        return FAKE_EOG


class FakeRuntime(Runtime):
    """Lorem ipsum, whatever the prompt; used when no model is installed, and by tests."""

    PROMPT_END = 0x1E  # record separator: ends the fake chat template
    # Short: the fake tokenizer spends a token per byte.
    reference_passages = (
        ("Say something.", "The library opens at nine and closes at six."),
        ("And another thing?", "Most loans last three weeks, and printing costs a little."),
    )

    def __init__(self, delay: float = 0.0, truncatable: bool = True, n_embd: int = 16,
                 session_ctx: int = 8192, n_batch: int = 64, layer: int = 2, max_words: int | None = None):
        super().__init__()
        self.delay = delay
        self.truncatable = truncatable
        self.n_embd = n_embd
        self.n_layer = 4
        self.layer = layer
        self.session_ctx = session_ctx
        self.n_batch = n_batch
        self.n_vocab = 257
        self.sampling = Sampling(greedy=True)
        self.unembed = np.random.default_rng(1).standard_normal((self.n_vocab, n_embd)).astype(np.float32) / math.sqrt(n_embd)
        self.max_words = max_words or len(PLACEHOLDER_TEXT.split()) + 1

    def describe(self) -> str:
        return "placeholder text (no model)"

    def _load(self):
        ctx = self._new_context()
        self.baseline_norm = self.reference(ctx).norm
        self.steer_norm = self.baseline_norm

    def _new_context(self) -> Context:
        return FakeContext(runtime=self, truncatable=self.truncatable)

    def tokenize(self, text: str, special: bool = False) -> list[int]:
        return list(text.encode())

    def piece(self, token: int) -> bytes:
        return bytes([token]) if token < 256 else b""

    def is_eog(self, token: int) -> bool:
        return token == FAKE_EOG

    def _prompt_ids(self, prompt: str) -> list[int]:
        return list(f"User: {prompt}\nAssistant:".encode()) + [self.PROMPT_END]

    def prompt_len_hint(self, tokens: list[int]) -> int:
        try:
            return tokens.index(self.PROMPT_END) + 1
        except ValueError:
            return 0
