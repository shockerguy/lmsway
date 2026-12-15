"""Context memory reconciliation, activation cache and steering, on the fake model.

The fake model's activations depend on every earlier token and its logits on every position's
activation (with steering), so a memory or cache that was not rolled back correctly shows up
as different numbers than a context that decoded the same tokens from scratch.
"""
import numpy as np
import pytest

from engine import CHECKPOINT_INTERVAL, FakeContext, FakeRuntime, GenerationError

PROMPT = list(b"User: write\nAssistant:") + [FakeRuntime.PROMPT_END]


def ids_for(text: str) -> list[int]:
    return PROMPT + list(text.encode())


@pytest.fixture(params=[True, False], ids=["truncatable", "hybrid"])
def runtime(request):
    rt = FakeRuntime(truncatable=request.param, n_batch=16)
    rt.baseline_norm = 1.0
    return rt


def fresh(runtime, ids, vec=None):
    ctx = FakeContext(runtime, truncatable=True)
    ctx.set_cvec(vec)
    ctx.sync(ids, mark=len(PROMPT))
    return ctx


def assert_same_state(ctx, ref):
    assert ctx.tokens == ref.tokens
    assert np.array_equal(ctx.activations(), ref.activations())
    assert np.allclose(ctx.logits(), ref.logits(), atol=1e-5)


BASE = "The quick brown fox jumps over the lazy dog. " * 4


@pytest.mark.parametrize("edit", [
    BASE[:40],  # deletion at the end (a rewind)
    BASE[:20] + "very " + BASE[20:],  # insertion
    BASE[:20] + BASE[30:],  # deletion in the middle
    BASE[:10] + "QUICK" + BASE[15:],  # replacement
    BASE + "And then it slept.",  # typed at the end
    "",  # everything deleted
])
def test_edits_reuse_the_prefix_and_match_a_fresh_decode(runtime, edit):
    ctx = runtime._new_context()
    ctx.sync(ids_for(BASE), mark=len(PROMPT))
    before = ctx.decoded
    ids = ids_for(edit)
    ctx.sync(ids, mark=len(PROMPT))
    assert_same_state(ctx, fresh(runtime, ids))
    common = len(PROMPT) + next((i for i, (a, b) in enumerate(zip(BASE, edit)) if a != b), min(len(BASE), len(edit)))
    redecoded = ctx.decoded - before
    if runtime.truncatable:
        # Only the changed tail is decoded again (one more token if logits are needed there).
        assert redecoded <= len(ids) - common + 1
    else:
        # A hybrid model goes back to the newest checkpoint at or before the change.
        assert redecoded <= len(ids) - common + CHECKPOINT_INTERVAL + 1


def test_generation_one_token_at_a_time_matches_a_batch_decode(runtime):
    ctx = runtime._new_context()
    text = ""
    ctx.sync(ids_for(text), mark=len(PROMPT))
    for ch in BASE[:60]:
        text += ch
        ctx.sync(ids_for(text), mark=len(PROMPT))
    assert_same_state(ctx, fresh(runtime, ids_for(text)))


def test_hybrid_rollback_without_checkpoints_starts_over():
    rt = FakeRuntime(truncatable=False, n_batch=16)
    ctx = rt._new_context()
    ctx.sync(ids_for(BASE))  # no mark: still checkpointed every CHECKPOINT_INTERVAL tokens
    ctx.checkpoints.clear()
    ctx.sync(ids_for(BASE[:30]))
    assert_same_state(ctx, fresh(rt, ids_for(BASE[:30])))


def test_activations_are_cached_without_the_steering_vector(runtime):
    ids = ids_for(BASE)
    plain = fresh(runtime, ids)
    vec = np.full(runtime.n_embd, 0.5, np.float32)
    steered = runtime._new_context()
    steered.set_cvec(vec)
    steered.sync(ids, mark=len(PROMPT))
    steered.recompute(ids, mark=len(PROMPT))  # steering from the start of the response
    assert np.allclose(steered.activations(), plain.activations(), atol=1e-6)
    assert not np.allclose(steered.logits(), plain.logits())


def test_setting_steering_redecodes_only_the_last_token(runtime):
    ids = ids_for(BASE)
    ctx = runtime._new_context()
    ctx.sync(ids, mark=len(PROMPT))
    baseline = ctx.logits().copy()
    before = ctx.decoded
    ctx.set_cvec(np.full(runtime.n_embd, 2.0, np.float32))
    ctx.sync(ids, mark=len(PROMPT))
    assert ctx.steered_from == len(ids) - 1
    if runtime.truncatable:
        assert ctx.decoded - before == 1
    assert not np.allclose(ctx.logits(), baseline)


def test_clearing_steering_restores_the_exact_baseline(runtime):
    ids = ids_for(BASE)
    ctx = runtime._new_context()
    ctx.sync(ids, mark=len(PROMPT))
    ctx.set_cvec(np.full(runtime.n_embd, 2.0, np.float32))
    more = ids + list(b"Steered words here.")
    for n in range(len(ids) + 1, len(more) + 1):  # generate under steering
        ctx.sync(more[:n], mark=len(PROMPT))
    ctx.set_cvec(None)
    ctx.sync(more, mark=len(PROMPT))
    assert ctx.steered_from is None
    assert_same_state(ctx, fresh(runtime, more))
    assert np.array_equal(ctx.logits(), fresh(runtime, more).logits())


def test_changing_alpha_redecodes_the_steered_part_only(runtime):
    ids = ids_for(BASE)
    ctx = runtime._new_context()
    ctx.sync(ids, mark=len(PROMPT))
    ctx.set_cvec(np.full(runtime.n_embd, 1.0, np.float32))
    more = ids + list(b"abc")
    for n in range(len(ids) + 1, len(more) + 1):
        ctx.sync(more[:n], mark=len(PROMPT))
    start = ctx.steered_from
    assert start == len(ids) - 1
    ctx.set_cvec(np.full(runtime.n_embd, 3.0, np.float32))
    ctx.sync(more, mark=len(PROMPT))
    assert ctx.steered_from == start
    # The same as steering with the new strength from the start.
    ref = runtime._new_context()
    ref.sync(ids, mark=len(PROMPT))
    ref.set_cvec(np.full(runtime.n_embd, 3.0, np.float32))
    for n in range(len(ids) + 1, len(more) + 1):
        ref.sync(more[:n], mark=len(PROMPT))
    assert np.allclose(ctx.logits(), ref.logits(), atol=1e-5)


def test_recompute_is_deterministic(runtime):
    ids = ids_for(BASE)
    a = runtime._new_context()
    a.sync(ids[:-5], mark=len(PROMPT))
    a.recompute(ids, mark=len(PROMPT))
    b = runtime._new_context()
    b.recompute(ids, mark=len(PROMPT))
    assert np.array_equal(a.logits(), b.logits())


def test_score_gives_teacher_forced_logprobs(runtime):
    ids = ids_for("abc")
    ctx = runtime._new_context()
    lp = ctx.score(ids, len(PROMPT))
    assert lp.shape == (3,) and np.all(lp <= 0)
    full = ctx.next_logprobs(ids, len(PROMPT))
    assert full.shape == (3, runtime.n_vocab)
    assert np.allclose(np.exp(full).sum(axis=1), 1.0, atol=1e-4)
    # Steering every position changes every prediction.
    ctx.set_cvec(np.full(runtime.n_embd, 1.0, np.float32))
    assert not np.allclose(ctx.next_logprobs(ids, len(PROMPT)), full)


def test_context_overflow_is_an_error():
    rt = FakeRuntime(session_ctx=40)
    ctx = rt._new_context()
    with pytest.raises(GenerationError):
        ctx.sync(ids_for(BASE))


def test_placeholder_sampling_spells_the_placeholder_text():
    from engine import FAKE_EOG, PLACEHOLDER_TEXT
    rt = FakeRuntime()
    ctx = rt._new_context()
    ids = list(PROMPT)
    out = b""
    for _ in range(30):
        ctx.sync(ids)
        t = ctx.sample([], rt.sampling)
        assert t != FAKE_EOG
        out += bytes([t])
        ids.append(t)
    assert PLACEHOLDER_TEXT.encode().startswith(out)
