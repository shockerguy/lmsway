"""The response as tokens and text, and steering vectors computed from its activations.

Character offsets are in Unicode code points (Python string indices) everywhere on the server;
the client converts from its UTF-16 offsets before sending.
"""
from __future__ import annotations

import codecs
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

EPS = 1e-8


class OutputText:
    """The response: token ids, the bytes each one produced, and the text they decode to.

    Model tokens are bytes, and a character can be split across two of them; `text` holds the
    characters completed so far and `spans[i]` the characters token i completed, so a token
    that ends inside a character has an empty span that the next token's span follows.
    """

    def __init__(self):
        self.ids: list[int] = []
        self.pieces: list[bytes] = []
        self.spans: list[tuple[int, int]] = []
        self.ends_clean: list[bool] = []  # no partial character is pending after token i
        self.text = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def append(self, token: int, piece: bytes) -> str:
        """Add a generated token; returns the characters it completed."""
        new = self._decoder.decode(piece)
        start = len(self.text)
        self.text += new
        self.ids.append(token)
        self.pieces.append(piece)
        self.spans.append((start, len(self.text)))
        self.ends_clean.append(self._decoder.getstate()[0] == b"")
        return new

    def _truncate(self, n: int):
        del self.ids[n:], self.pieces[n:], self.spans[n:], self.ends_clean[n:]
        self.text = self.text[:self.spans[-1][1]] if self.spans else ""
        self._decoder.reset()

    def set_text(self, text: str, tokenize: Callable[[str], list[int]], piece: Callable[[int], bytes]):
        """Make the response `text`, keeping the tokens it still starts with.

        The tokens are kept up to the longest common prefix of the old and new text (and up to
        a token boundary); the rest of the new text is tokenized on its own, without special
        tokens, so text the user typed that looks like a control token stays text. Within a
        word the last kept token goes too, so the word is tokenized as a whole again.
        """
        if text == self.text and (not self.ends_clean or self.ends_clean[-1]):
            return
        prefix = 0
        limit = min(len(text), len(self.text))
        while prefix < limit and text[prefix] == self.text[prefix]:
            prefix += 1
        keep = 0
        for i, (_, end) in enumerate(self.spans):
            if end > prefix:
                break
            if self.ends_clean[i]:
                keep = i + 1
        if keep:
            boundary = self.spans[keep - 1][1]
            if 0 < boundary < len(text) and not text[boundary - 1].isspace() and not text[boundary].isspace():
                keep -= 1
                while keep and not self.ends_clean[keep - 1]:
                    keep -= 1
        self._truncate(keep)
        rest = text[len(self.text):]
        if rest:
            for token in tokenize(rest):
                self.append(token, piece(token))
        if self.text != text:
            # The tokenizer does not round-trip this text exactly (rare): the text is what the
            # user sees and what the words are split from, so it wins.
            self.text = text

    def __len__(self):
        return len(self.ids)


def tokens_in_span(spans: list[tuple[int, int]], char_start: int, char_end: int) -> list[int]:
    """Indices of the tokens whose characters overlap [char_start, char_end).

    A token that only started a character (an empty span) counts if that character does."""
    picked = []
    for i, (s, e) in enumerate(spans):
        if s < char_end and (e > char_start if e > s else s >= char_start):
            picked.append(i)
    return picked


@dataclass
class SteeringVector:
    unit: np.ndarray  # unit-length direction at the steering layer
    alpha: float
    char_start: int
    char_end: int
    n_pos: int  # highlighted tokens it was computed from
    n_neg: int  # other response tokens it was contrasted with (0: none, or the neutral reference)

    def scaled(self, baseline_norm: float) -> np.ndarray:
        return (self.unit * (self.alpha * baseline_norm)).astype(np.float32)


def compute_steering_vector(rows: np.ndarray, spans: list[tuple[int, int]], char_start: int,
                            char_end: int, alpha: float, reference: np.ndarray | None = None) -> SteeringVector:
    """Direction toward the response tokens inside [char_start, char_end).

    rows[i] is the activation of response token i. With a `reference` (the mean activation of
    neutral text, Runtime.reference), v = mean(inside) - reference: what sets the highlight
    apart from ordinary text, its style and its content both. Without one, v = mean(inside) -
    mean(outside), which cancels what the whole response shares (its context, and any style
    that runs through it), leaving mostly what the highlight says; with nothing outside,
    v = mean(inside). The result is normalized: its strength is alpha times the model's
    typical residual norm (SteeringVector.scaled).
    """
    if len(rows) != len(spans):
        raise ValueError(f"{len(rows)} activations for {len(spans)} tokens")
    if not 0 <= char_start < char_end:
        raise ValueError("empty selection")
    inside = tokens_in_span(spans, char_start, char_end)
    if not inside:
        raise ValueError("the selection covers no tokens of the response")
    mask = np.zeros(len(rows), dtype=bool)
    mask[inside] = True
    mean_pos = rows[mask].astype(np.float64).mean(axis=0)
    if reference is not None:
        n_neg = 0
        v = mean_pos - reference.astype(np.float64)
    else:
        n_neg = int((~mask).sum())
        v = mean_pos - rows[~mask].astype(np.float64).mean(axis=0) if n_neg else mean_pos
    unit = v / (np.linalg.norm(v) + EPS)
    return SteeringVector(unit.astype(np.float32), float(alpha), char_start, char_end, len(inside), n_neg)


def utf16_to_codepoints(text: str, offset: int) -> int:
    """A UTF-16 offset into `text` (as a browser counts) as a code point offset."""
    units = 0
    for i, ch in enumerate(text):
        if units >= offset:
            return i
        units += 2 if ord(ch) > 0xFFFF else 1
    return len(text)
