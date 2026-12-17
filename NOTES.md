# Notes

## Possible: a style / content toggle for steering

Today a steering vector is the highlight's mean activation minus the mean of ordinary text (the
20 reference passages in `server/reference_passages.py`, see `Runtime.reference`). That keeps
*both* what the highlight says and how it says it: highlighting "The sea was a restless beast,
churning with waves that rose like angry giants" steers toward storms and the sea *and* toward
lush, figurative prose. A toggle would let the user pick one of the two.

Three modes, all built from activations the server already has or can get in one extra decode:

- **Both** (the current default): `v = mean(highlight) - reference.mean`.
- **Content** (what the highlight is about, not its voice): `v = mean(highlight) - mean(rest of
  the response)`. This is the old contrast, still in `compute_steering_vector` (call it without
  `reference`). Whatever the highlight shares with the rest of the response cancels out: in a
  response written in one voice throughout, that is the voice, so what is left is mostly the
  highlight's subject matter. Its weakness: it is only "content" when the rest of the response
  shares the highlight's style, and it is empty when the highlight is the whole response.
  A cleaner alternative is the mirror image of the style mode below:
  `v = mean(plain paraphrase) - reference.mean` (the highlight's content, in an ordinary voice).
- **Style** (how it is written, not what about): `v = mean(highlight) - mean(plain paraphrase)`.
  The paraphrase holds the same content in an ordinary voice, so subtracting it leaves the voice.
  To get one, on `steer_set` the server generates an unsteered, greedy paraphrase of the
  highlight with a fixed prompt (e.g. "Rewrite this plainly, keeping its meaning: <highlight>"),
  then decodes it as a response the same way the highlight was (after the same prompt and
  response text, so its position and context match) and takes its tokens' mean activation.
  Cost: one short generation (~1-2x the highlight's length in tokens) per `steer_set`: well
  under a second on a GPU, a few seconds on a CPU. Could be cached per (highlight text, layer).
  A cheaper approximation with no generation: project the content direction (the content mode's
  vector) out of the "both" vector and keep the remainder.

Protocol and UI:

- `steer_set` gets an optional `"mode": "both" | "style" | "content"` (default `both`), echoed in
  `steer_status`. `steer_alpha` keeps the vector, so the mode cannot change without recomputing:
  a mode change sends a new `steer_set`.
- A three-way toggle next to the strength slider in `SteerBar` and `SettingsPanel`, saved with the
  other settings in `client/src/settings.ts`.
- Calibration (`server/calibration.py`) builds its vectors in the "both" mode. The other modes
  give vectors of a different kind, whose strength at a given alpha may differ: check them with
  the drift curve and generated samples before trusting one shared `steer_norm`, and calibrate
  per mode if they disagree.


## Multiple steering vectors/phrases

## Abliterated model support

## General model support