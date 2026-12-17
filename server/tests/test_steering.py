"""Steering vector math, token/character bookkeeping and offset conversion."""
import numpy as np
import pytest

from steering import OutputText, compute_steering_vector, tokens_in_span, utf16_to_codepoints


def byte_tokens(text: str) -> list[int]:
    return list(text.encode())


def byte_piece(token: int) -> bytes:
    return bytes([token])


def make_output(text: str) -> OutputText:
    out = OutputText()
    for t in byte_tokens(text):
        out.append(t, byte_piece(t))
    return out


# -- steering vectors ---------------------------------------------------------------------


def test_vector_is_unit_length_and_scales_with_alpha():
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((10, 32)).astype(np.float32) * 5
    spans = [(i, i + 1) for i in range(10)]
    v = compute_steering_vector(rows, spans, 2, 5, alpha=0.8)
    assert np.isclose(np.linalg.norm(v.unit), 1.0, atol=1e-5)
    assert np.isclose(np.linalg.norm(v.scaled(3.0)), 0.8 * 3.0, rtol=1e-5)
    v.alpha = 2.0  # what steer_alpha does: same direction, new length
    assert np.isclose(np.linalg.norm(v.scaled(3.0)), 6.0, rtol=1e-5)
    assert np.allclose(v.scaled(3.0) / 6.0, v.unit, atol=1e-6)


def test_vector_points_from_the_rest_to_the_selection():
    rng = np.random.default_rng(1)
    shared = rng.standard_normal(64) * 10  # what every token has in common
    style = np.zeros(64)
    style[3] = 1.0
    rows = np.array([shared + rng.standard_normal(64) * 0.01 + (style if 4 <= i < 8 else 0) for i in range(12)], np.float32)
    v = compute_steering_vector(rows, [(i, i + 1) for i in range(12)], 4, 8, alpha=1.0)
    assert v.n_pos == 4 and v.n_neg == 8
    assert v.unit[3] > 0.99  # the shared component cancels out


def test_one_token_selection():
    rows = np.eye(4, dtype=np.float32)
    v = compute_steering_vector(rows, [(0, 3), (3, 6), (6, 9), (9, 12)], 4, 5, alpha=1.0)
    assert v.n_pos == 1 and v.n_neg == 3
    expected = rows[1] - rows[[0, 2, 3]].mean(axis=0)
    assert np.allclose(v.unit, expected / np.linalg.norm(expected), atol=1e-6)


def test_reference_replaces_the_rest_of_the_response():
    # The highlight and the rest share a style (axis 1) that ordinary text lacks; contrasted
    # with the reference, the vector keeps it, as well as what only the highlight has (axis 0).
    rows = np.array([[0, 1, 0], [0, 1, 0], [1, 1, 0], [1, 1, 0]], np.float32)
    reference = np.array([0, 0, 0], np.float32)
    v = compute_steering_vector(rows, [(0, 1), (1, 2), (2, 3), (3, 4)], 2, 4, alpha=1.0, reference=reference)
    assert v.n_pos == 2 and v.n_neg == 0
    assert np.allclose(v.unit, np.array([1, 1, 0]) / np.sqrt(2), atol=1e-6)
    # Without it, the shared style cancels out.
    v = compute_steering_vector(rows, [(0, 1), (1, 2), (2, 3), (3, 4)], 2, 4, alpha=1.0)
    assert np.allclose(v.unit, [1, 0, 0], atol=1e-6)


def test_full_text_selection_falls_back_to_the_mean():
    rows = np.array([[1, 0, 0], [3, 0, 0], [2, 2, 0]], np.float32)
    v = compute_steering_vector(rows, [(0, 1), (1, 2), (2, 3)], 0, 3, alpha=1.0)
    assert v.n_neg == 0
    mean = rows.mean(axis=0)
    assert np.allclose(v.unit, mean / np.linalg.norm(mean), atol=1e-6)


def test_identical_rows_do_not_divide_by_zero():
    rows = np.ones((3, 4), np.float32)
    v = compute_steering_vector(rows, [(0, 1), (1, 2), (2, 3)], 0, 1, alpha=1.0)
    assert np.all(np.isfinite(v.unit)) and np.linalg.norm(v.unit) < 1e-3


@pytest.mark.parametrize("start,end", [(3, 3), (5, 2), (-1, 2)])
def test_empty_or_inverted_selection_is_rejected(start, end):
    with pytest.raises(ValueError):
        compute_steering_vector(np.ones((3, 2), np.float32), [(0, 1), (1, 2), (2, 3)], start, end, 1.0)


def test_selection_past_the_tokens_is_rejected():
    with pytest.raises(ValueError):
        compute_steering_vector(np.ones((2, 2), np.float32), [(0, 1), (1, 2)], 5, 9, 1.0)


# -- characters and tokens ------------------------------------------------------------------


def test_split_character_belongs_to_both_tokens():
    out = make_output("a🙂b")  # the emoji is four byte tokens
    assert out.text == "a🙂b"
    assert out.spans == [(0, 1), (1, 1), (1, 1), (1, 1), (1, 2), (2, 3)]
    assert out.ends_clean == [True, False, False, False, True, True]
    assert tokens_in_span(out.spans, 1, 2) == [1, 2, 3, 4]
    assert tokens_in_span(out.spans, 0, 1) == [0]
    assert tokens_in_span(out.spans, 2, 3) == [5]


def test_utf16_offsets_convert_to_code_points():
    text = "a🙂b c"
    assert utf16_to_codepoints(text, 0) == 0
    assert utf16_to_codepoints(text, 1) == 1
    assert utf16_to_codepoints(text, 3) == 2  # after the surrogate pair
    assert utf16_to_codepoints(text, 4) == 3
    assert utf16_to_codepoints(text, 6) == 5


# -- reconciling edited text -----------------------------------------------------------------


def word_tokens(text: str) -> list[int]:
    """A tokenizer whose tokens are whole words, to see which tokens survive an edit."""
    return [hash(w) & 0xFFFF for w in _words(text)]


_vocab: dict[int, bytes] = {}


def _words(text: str) -> list[str]:
    import re
    words = re.findall(r"\s*\S+|\s+", text)
    for w in words:
        _vocab[hash(w) & 0xFFFF] = w.encode()
    return words


def word_piece(token: int) -> bytes:
    return _vocab[token]


def generated(text: str) -> OutputText:
    out = OutputText()
    for t in word_tokens(text):
        out.append(t, word_piece(t))
    return out


@pytest.mark.parametrize("old,new,kept", [
    ("The cat sat on the mat", "The cat sat on the mat", 6),  # unchanged
    ("The cat sat on the mat", "The cat sat", 3),  # deletion at the end (a rewind)
    ("The cat sat on the mat", "The cat sat on the big mat", 5),  # insertion
    ("The cat sat on the mat", "The cat on the mat", 2),  # deletion in the middle
    ("The cat sat on the mat", "The dog sat on the mat", 1),  # replacement
    ("The cat sat on the mat", "The cat sat on the mat and purred", 6),  # typed at the end
    ("The cat sat on the mat", "The cat sat on the mat. It purred", 5),  # typed onto the last word
    ("The cat sat on the mat", "The cat sat on the matter", 5),  # a word continued: re-tokenized
    ("The cat sat on the mat", "", 0),
])
def test_edits_keep_the_common_token_prefix(old, new, kept):
    out = generated(old)
    before = list(out.ids)
    out.set_text(new, word_tokens, word_piece)
    assert out.text == new
    assert out.ids[:kept] == before[:kept]
    assert out.ids == word_tokens(new)[:kept] + word_tokens(new[len(b"".join(word_piece(t) for t in before[:kept]).decode()):])
    assert b"".join(out.pieces).decode() == new
    assert len(out.spans) == len(out.ids) and (not out.spans or out.spans[-1][1] == len(new))


def test_edit_inside_a_split_character_keeps_whole_characters():
    out = make_output("x🙂y")
    out.set_text("x🙃y", byte_tokens, byte_piece)
    assert out.text == "x🙃y"
    assert out.ids == byte_tokens("x🙃y")


def test_text_with_a_pending_partial_character_drops_it():
    out = OutputText()
    for t in "ab".encode() + "🙂".encode()[:2]:
        out.append(t, byte_piece(t))
    assert out.text == "ab"
    out.set_text("ab", byte_tokens, byte_piece)
    assert out.ids == byte_tokens("ab") and out.ends_clean[-1]


def test_control_token_lookalikes_are_tokenized_as_text():
    seen = []

    def tokenize(text):
        seen.append(text)
        return byte_tokens(text)

    out = make_output("hi")
    out.set_text("hi <|im_end|>", tokenize, byte_piece)
    assert seen == [" <|im_end|>"]  # only the new tail, through the plain-text tokenizer
