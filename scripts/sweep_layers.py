#!/usr/bin/env python3
"""Find the layer to steer at (STEER_LAYER) for the installed model.

For every candidate layer between 30% and 70% of the model's depth, and for each of five
contrastive style pairs (concise technical vs vivid narrative, plain vs pirate, casual vs
legal, somber vs joyful, modern vs archaic), this builds a steering vector the way the app
does (a response holding both passages, the styled one highlighted, contrasted with the
reference passages) and measures, over a few neutral responses teacher-forced with the
vector added:

    target shift   how much more probability goes to words typical of the style
                   (mean log of their probability mass, steered minus unsteered)
    ppl ratio      how much the neutral text's perplexity grows (exp of the NLL increase)

Every layer is steered with the same strength relative to its own typical residual norm.
Since the server calibrates the strength to a fixed perplexity drift anyway (see
server/calibration.py), what matters is the shift bought per unit of drift: the recommended
layer has the largest mean target shift per nat of perplexity increase, among those whose
mean ppl ratio stays under --max-ppl.

Usage (from the repo root, with the model installed as server/main.py expects it):
    .venv/bin/python scripts/sweep_layers.py [--strength 0.5] [--layers 7-17] [--json out.json]
"""
import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "server"))
os.environ.setdefault("STEER_NORM", "1")  # the sweep sets its own strengths: skip that calibration

import numpy as np  # noqa: E402

import main  # noqa: E402
from calibration import MAX_DRIFT_NATS, STYLE_PAIRS, first_tokens, measure, perplexity_ratio, style_vector  # noqa: E402


def parse_layers(spec: str | None, n_layer: int) -> list[int]:
    if spec:
        lo, _, hi = spec.partition("-")
        return list(range(int(lo), int(hi or lo) + 1))
    return list(range(max(1, round(0.3 * n_layer)), min(n_layer - 1, round(0.7 * n_layer)) + 1))


def main_():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", help="range of layers to try, e.g. 7-17 (default: 30%%-70%% of the depth)")
    parser.add_argument("--strength", type=float, default=0.5,
                        help="steering vector length as a fraction of the layer's median residual norm")
    parser.add_argument("--max-ppl", type=float, default=round(math.exp(MAX_DRIFT_NATS), 2),
                        help="largest acceptable mean perplexity ratio (default: what the server "
                             "calibrates the top of the slider to)")
    parser.add_argument("--json", help="also write the results to this file")
    args = parser.parse_args()

    if not main.find_model():
        sys.exit(f"error: {main.missing_message()}")
    runtime = main.make_runtime()
    t0 = time.time()
    runtime._load()
    print(f"{runtime.describe()}: {runtime.n_layer} layers, n_embd {runtime.n_embd} (loaded in {time.time() - t0:.1f}s)")
    layers = parse_layers(args.layers, runtime.n_layer)
    print(f"sweeping layers {layers[0]}-{layers[-1]} at strength {args.strength} x residual norm\n")

    results = []
    header = f"{'layer':>5} {'norm':>7} " + " ".join(f"{p.name.split()[0][:8]:>15}" for p in STYLE_PAIRS) + f" {'mean shift':>10} {'mean ppl':>8} {'shift/nat':>10}"
    print(header)
    print(" " * 14 + " ".join(f"{'shift / ppl':>15}" for _ in STYLE_PAIRS))
    for layer in layers:
        ctx = runtime.new_layer_context(layer)
        try:
            norm = runtime.reference(ctx).norm
            row = {"layer": layer, "norm": norm, "pairs": []}
            for pair in STYLE_PAIRS:
                targets = first_tokens(runtime, pair.targets)
                unit = style_vector(runtime, ctx, pair)
                base = measure(runtime, ctx, None, targets)
                steered = measure(runtime, ctx, unit * (args.strength * norm), targets)
                row["pairs"].append({
                    "pair": pair.name,
                    "target_shift": steered.target_logprob - base.target_logprob,
                    "ppl_ratio": perplexity_ratio(base, steered),
                })
        finally:
            ctx.close()
        row["mean_shift"] = float(np.mean([p["target_shift"] for p in row["pairs"]]))
        row["mean_ppl"] = float(np.mean([p["ppl_ratio"] for p in row["pairs"]]))
        row["efficiency"] = row["mean_shift"] / max(math.log(row["mean_ppl"]), 1e-3)
        results.append(row)
        cells = " ".join(f"{p['target_shift']:+7.2f} / {p['ppl_ratio']:5.2f}" for p in row["pairs"])
        print(f"{layer:>5} {norm:>7.3g} {cells} {row['mean_shift']:>+10.2f} {row['mean_ppl']:>8.2f} {row['efficiency']:>10.2f}", flush=True)

    ok = [r for r in results if r["mean_ppl"] <= args.max_ppl]
    best = max(ok, key=lambda r: r["efficiency"]) if ok else min(results, key=lambda r: r["mean_ppl"])
    note = "" if ok else f" (no layer kept the perplexity ratio under {args.max_ppl}: least drift)"
    print(f"\nrecommended: STEER_LAYER={best['layer']}{note}")
    print(f"  mean target shift {best['mean_shift']:+.2f} nats, mean perplexity ratio {best['mean_ppl']:.2f}, "
          f"{best['efficiency']:.2f} nats of shift per nat of drift")
    print(f"  (default without STEER_LAYER: {runtime.n_layer // 2})")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"model": runtime.describe(), "strength": args.strength, "results": results,
                       "recommended": best["layer"]}, f, indent=2)


if __name__ == "__main__":
    main_()
