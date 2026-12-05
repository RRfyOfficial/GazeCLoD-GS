"""
Statistics at the level of people for the results CSVs from eval_gaze_lod.py
(numpy only, no GPU).

Every comparison is paired: a policy and its baseline are scored on the same
frame (same viewer, same moment, same budget). The ~30 frames from one viewer
aren't independent, so the viewer is the unit of evidence, not the frame.

Usage (from the repo root):
    python gazeclod/stats_people.py output/playroom_clod/gaze_lod/results_e1.csv
    python gazeclod/stats_people.py output/truck_clod/gaze_lod/results_e1b.csv --pairs gaze_k2:head_k2
    python gazeclod/stats_people.py <csv> --regions fov full r0 r1 r2 --s 8 12 16
By default every policy is compared with uniform at s = 8, 12, 16 over the fovea and the full frame.
Writes <csv without .csv>_people.md and _people.tex next to the CSV (or at --out <prefix>).
"""
import argparse
import csv
import math
import os
from collections import defaultdict
from math import comb

import numpy as np


def sign_test_p(k, n):
    """Two-sided sign test: the chance of a split at least this lopsided if each viewer were a coin flip."""
    # For example, 24 viewers out of 24 better gives p = 1.2e-7.
    if n == 0:
        return float("nan")
    m = max(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(m, n + 1)) / 2 ** n)


def load(path):
    """Read a results CSV into {policy: {(fold, user, row, s): row}}."""
    out = defaultdict(dict)
    for r in csv.DictReader(open(path, newline="")):
        out[r["policy"]][(r["fold"], r["user"], r["row"], float(r["s"]))] = r
    return out


def compare(data, pol, base, s, region, boot, seed):
    col = f"mse_{region}"
    per_viewer = defaultdict(list)
    mp, mb = [], []
    for key, rp in data[pol].items():
        # Only frames at this budget that both policies have.
        if key[3] != s or key not in data[base]:
            continue
        a, b = float(rp[col]), float(data[base][key][col])
        if a != a or b != b:  # NaN: region had too few pixels in this frame
            continue
        # Gain on this frame in dB: 10 log10(MSE_baseline / MSE_policy), which equals PSNR_policy - PSNR_baseline.
        per_viewer[key[1]].append(10 * math.log10(max(b, 1e-10) / max(a, 1e-10)))
        mp.append(a)
        mb.append(b)
    if not per_viewer:
        return None
    viewers = sorted(per_viewer)
    arrays = [np.array(per_viewer[v]) for v in viewers]
    allg = np.concatenate(arrays)
    # 95% range: resample whole VIEWERS with replacement and recompute the median over their frames.
    rng = np.random.default_rng(seed)
    meds = [np.median(np.concatenate([arrays[i] for i in rng.integers(0, len(arrays), len(arrays))]))
            for _ in range(boot)]
    lo, hi = np.percentile(meds, [2.5, 97.5])
    # Viewers better: how many viewers have a positive median gain of their own.
    vmed = np.array([np.median(a) for a in arrays])
    k = int((vmed > 0).sum())
    # pooled is the gain of the average error over all frames. The worst frames dominate it, so if it
    # disagrees with the median, the bad frames tell a different story than the typical frame.
    return {"median": float(np.median(allg)), "lo": float(lo), "hi": float(hi), "viewers_pos": k,
            "viewers": len(viewers), "sign_p": sign_test_p(k, len(viewers)),
            "frames_pos": float(np.mean(allg > 0)), "frames": int(allg.size),
            "pooled": 10 * math.log10(np.mean(mb) / np.mean(mp))}


def tex_escape(s):
    return s.replace("_", r"\_")


def main():
    ap = argparse.ArgumentParser(description="People-level statistics for GazeCLoD-GS results (see the top of this file).")
    ap.add_argument("csv", help="results_<tag>.csv from eval_gaze_lod.py")
    ap.add_argument("--pairs", nargs="*", default=None, metavar="POLICY:BASELINE",
                    help="comparisons to run (default: every policy against uniform)")
    ap.add_argument("--s", type=float, nargs="+", default=[8, 12, 16], help="budgets (uniform scales)")
    ap.add_argument("--regions", nargs="+", default=["fov", "full"],
                    help="mse_<region> columns: fov, full, per, or rings r0 ... r5")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output prefix (default: the CSV path without .csv)")
    args = ap.parse_args()

    data = load(args.csv)
    if args.pairs:
        pairs = [tuple(p.split(":", 1)) for p in args.pairs]
    else:
        pairs = [(p, "uniform") for p in sorted(data) if p != "uniform"]
    for p, b in pairs:
        for name in (p, b):
            if name not in data:
                raise SystemExit(f"policy '{name}' is not in {args.csv}. Policies: {', '.join(sorted(data))}")

    rows = []
    for p, b in pairs:
        for s in args.s:
            for reg in args.regions:
                st = compare(data, p, b, s, reg, args.boot, args.seed)
                if st:
                    rows.append((p, b, s, reg, st))

    # The same table twice: Markdown to read, LaTeX to paste into a report.
    head = "| Policy | vs | s | Region | Median gain (dB) | 95% range (viewers resampled) | Viewers better | Sign p | Frames better | Pooled gain (dB) |"
    md = [f"People-level statistics for `{os.path.basename(args.csv)}` (paired per frame, "
          f"bootstrap over viewers with {args.boot} draws, seed {args.seed}).\n", head, "|" + "---|" * 10]
    for p, b, s, reg, st in rows:
        md.append(f"| {p} | {b} | {s:g} | {reg} | {st['median']:+.2f} | [{st['lo']:+.2f}, {st['hi']:+.2f}] "
                  f"| {st['viewers_pos']}/{st['viewers']} | {st['sign_p']:.1e} | {100 * st['frames_pos']:.0f}% "
                  f"| {st['pooled']:+.2f} |")
    md.append("\nGain = PSNR of the policy minus PSNR of the baseline on the same frame. Pooled = gain of the average "
              "error over all frames, which the worst frames dominate.")
    tex = [r"\begin{tabular}{llrlrcccr}", r"\toprule",
           r"Policy & vs & $s$ & Region & Median & 95\% range & Viewers & Sign $p$ & Pooled \\", r"\midrule"]
    for p, b, s, reg, st in rows:
        tex.append(f"{tex_escape(p)} & {tex_escape(b)} & {s:g} & {reg} & {st['median']:+.2f} & "
                   f"[{st['lo']:+.2f}, {st['hi']:+.2f}] & {st['viewers_pos']}/{st['viewers']} & "
                   f"{st['sign_p']:.1e} & {st['pooled']:+.2f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]

    prefix = args.out or (args.csv[:-4] if args.csv.endswith(".csv") else args.csv)
    open(prefix + "_people.md", "w").write("\n".join(md) + "\n")
    open(prefix + "_people.tex", "w").write("\n".join(tex) + "\n")
    print("\n".join(md))
    print(f"\nWrote {prefix}_people.md and {prefix}_people.tex")


if __name__ == "__main__":
    main()
