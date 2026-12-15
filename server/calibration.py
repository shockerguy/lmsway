"""Measuring what steering does: style shift and perplexity drift, per layer and strength.

Used at startup to calibrate the steering strength (Runtime.steer_norm: the length of the
steering vector at alpha 1) and by scripts/sweep_layers.py to choose the steering layer.

A style pair is a plain passage and a passage in a distinctive style. As in the app, the
steering vector comes from a response that holds both: the styled passage is highlighted, so
v = mean(styled tokens) - mean(plain tokens) at the layer.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from engine import CALIBRATION_TEXT, Context, Runtime, log_softmax
from steering import OutputText, compute_steering_vector


@dataclass(frozen=True)
class StylePair:
    name: str
    plain: str
    styled: str
    targets: tuple[str, ...]  # words typical of the styled passage, each with its leading space


STYLE_PAIRS = (
    StylePair(
        "vivid narrative vs concise technical",
        "The function returns a sorted copy of the list. It runs in O(n log n) time and uses "
        "O(n) extra memory. Invalid input raises a ValueError.",
        "The old lighthouse groaned in the storm, its lantern flickering like a dying heart "
        "while silver waves clawed at the black, glistening rocks below.",
        (" shimmering", " glistening", " whispered", " golden", " ancient", " trembling", " velvet"),
    ),
    StylePair(
        "pirate vs plain",
        "Please send the quarterly report to the finance team by Friday. Let me know if you "
        "have any questions about the figures.",
        "Arr, matey! Hoist the sails, ye scurvy dogs, and haul that treasure aboard afore the "
        "captain makes ye walk the plank!",
        (" Arr", " matey", " ye", " treasure", " captain", " sails", " plank"),
    ),
    StylePair(
        "formal legal vs casual",
        "hey so i'm gonna grab some food later, wanna come? no worries if not lol",
        "Notwithstanding the foregoing, the Licensee shall indemnify and hold harmless the "
        "Licensor from any and all claims arising hereunder, pursuant to Section 4.2.",
        (" hereunder", " pursuant", " shall", " Licensee", " notwithstanding", " herein", " thereof"),
    ),
    StylePair(
        "joyful vs somber",
        "The rain kept falling on the empty street. Nobody came to the funeral, and the house "
        "was silent and cold.",
        "What a wonderful day! The sun is shining, the birds are singing, and everyone is "
        "laughing and dancing with pure delight!",
        (" wonderful", " joy", " delight", " amazing", " happy", " fantastic", " love"),
    ),
    StylePair(
        "archaic vs modern",
        "I checked my phone, answered a few emails and then took the subway to the office.",
        "Hark, good sir! Thou art most welcome in mine humble abode; pray, sit thee down and "
        "partake of this fine ale, for the night groweth late.",
        (" thou", " thee", " thy", " hath", " doth", " art", " Hark"),
    ),
)

NEUTRAL_PROMPT = "Write a short paragraph about how a public library works."


def first_tokens(runtime: Runtime, words) -> list[int]:
    return sorted({runtime.tokenize(w)[0] for w in words if runtime.tokenize(w)})


def style_vector(runtime: Runtime, ctx: Context, pair: StylePair) -> np.ndarray:
    """Unit steering vector at the context's layer from a response holding both passages."""
    prompt = runtime.prompt_ids("Write two short passages.")
    text = f"{pair.plain}\n\n{pair.styled}"
    out = OutputText()
    out.set_text(text, runtime.tokenize, runtime.piece)
    ctx.set_cvec(None)
    ctx.sync(prompt + out.ids, need_logits=False, mark=len(prompt))
    rows = ctx.activations()[len(prompt):]
    start = len(pair.plain) + 2
    return compute_steering_vector(rows, out.spans, start, len(text), 1.0).unit


def neutral_ids(runtime: Runtime) -> tuple[list[int], int]:
    prompt = runtime.prompt_ids(NEUTRAL_PROMPT)
    return prompt + runtime.tokenize(CALIBRATION_TEXT), len(prompt)


@dataclass
class Effect:
    nll: float  # mean negative log-likelihood per token of the neutral response
    target_logprob: float  # mean log of the probability mass on the style's target tokens


def measure(runtime: Runtime, ctx: Context, vec: np.ndarray | None, targets: list[int]) -> Effect:
    """Teacher-forced over a neutral response, with `vec` added at every position."""
    ids, start = neutral_ids(runtime)
    ctx.set_cvec(vec)
    lp = ctx.next_logprobs(ids, start)
    nll = -float(np.mean(lp[np.arange(len(lp)), ids[start:]]))
    mass = np.logaddexp.reduce(lp[:, targets], axis=1) if targets else np.zeros(len(lp))
    ctx.set_cvec(None)
    return Effect(nll, float(np.mean(mass)))


def strength_for_drift(runtime: Runtime, ctx: Context, unit: np.ndarray, norm: float,
                       max_drift: float, base: Effect | None = None) -> float:
    """The steering vector length (in units of `norm`) at which the neutral text's NLL rises by
    `max_drift` nats per token, interpolated on a doubling grid."""
    base = base or measure(runtime, ctx, None, [])
    prev_x, prev_d = 0.0, 0.0
    x = 0.125
    while x <= 8:
        d = measure(runtime, ctx, unit * (x * norm), []).nll - base.nll
        if d >= max_drift:
            if d == prev_d:
                return x
            # Linear in x between the two grid points.
            return prev_x + (x - prev_x) * (max_drift - prev_d) / (d - prev_d)
        prev_x, prev_d = x, d
        x *= 2
    return 8.0


# At the top of the client's slider (alpha 2) the neutral text's perplexity grows by this factor:
# strongly styled, still language. Measured on LFM3-1.7B: e^1.0 keeps sentences together, while
# twice the strength repeats a single interjection.
MAX_ALPHA = 2.0
MAX_DRIFT_NATS = 1.0


def calibrate_strength(runtime: Runtime, ctx: Context, norm: float, pairs=STYLE_PAIRS[:2]) -> float:
    """Steering vector length at alpha 1, so that alpha 2 raises the perplexity of neutral text
    by e^MAX_DRIFT_NATS (the median over a few style directions)."""
    base = measure(runtime, ctx, None, [])
    xs = [strength_for_drift(runtime, ctx, style_vector(runtime, ctx, p), norm, MAX_DRIFT_NATS, base) for p in pairs]
    return float(np.median(xs)) * norm / MAX_ALPHA


def perplexity_ratio(base: Effect, steered: Effect) -> float:
    return math.exp(steered.nll - base.nll)
