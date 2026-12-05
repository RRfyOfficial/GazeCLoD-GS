"""
Render-time test at bigger, VR-like image sizes.

The main experiment renders at 512 x 512. A VR headset renders much bigger
images (one Quest Pro eye is about 1800 x 1920), so this checks whether the
Gaussians GazeCLoD-GS saves turn into time saved there.

Close other GPU programs and keep a laptop plugged in, or the numbers will be noisy.
Run from the repo root, e.g.:
    python gazeclod/timing.py -m output/truck_clod --scene truck --heat <gaze heat>+<head heat>
Writes <model>/gaze_lod/timing_<tag>.csv and prints (and saves) a summary table.
"""
import argparse
import csv
import math
import os
import sys
from collections import defaultdict

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gazeclod import gaze_io as G  # noqa: E402
from gazeclod.cam_utils import make_minicam  # noqa: E402
from gazeclod.common import load_model, lod_pipe, render_rgb  # noqa: E402
from gazeclod.eval_gaze_lod import HeatBank  # noqa: E402
from gazeclod.heatmap import fixation_rows  # noqa: E402
from gazeclod.lod_policy import LodState, match_budget, s_vector, user_number  # noqa: E402

# Share of Gaussians in view GazeCLoD-GS (head + gaze, k = 4) can drop and still match plain CLoD-GS's
# median quality where people look, from the 512 x 512 experiment (budgets where it could be measured).
SAVINGS = {"truck": "4:0.13,8:0.13,12:0.23,16:0.35", "playroom": "8:0.23,12:0.30,16:0.32"}


def cuda_ms(fn, keep=False):
    # Time fn on the GPU with CUDA events. keep=True also returns fn's result.
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    out = fn()
    b.record()
    torch.cuda.synchronize()
    return (a.elapsed_time(b), out) if keep else a.elapsed_time(b)


def screen_work(radii, size):
    """How much of the screen the drawn Gaussians cover, from each one's radius r in pixels."""
    r = radii[radii > 0].float()
    # tiles: about how many 16x16 tiles each Gaussian touches, (2r/16 + 1)^2, summed. The rasterizer blends
    # every Gaussian into every pixel of every tile it touches, so this tracks its work.
    # cover: total area pi r^2 over the number of pixels, about how many Gaussians lie over an average pixel.
    return float(((2 * r / 16 + 1) ** 2).sum()), float((math.pi * r ** 2).sum() / (size * size))


def test_moments(bank, eyenav, site, scene):
    """One moment per viewer: the middle steady glance of their session, with heat from the other team."""
    traces = {G.user_id(p): p for p in G.list_traces(eyenav, site, scene)}
    out = []
    for uid in bank.users:
        tr = G.to_scene(G.load_trace(traces[uid]))
        rows, _ = fixation_rows(tr, 0.5, 100.0)
        i = int(rows[len(rows) // 2])
        # Heat from the other team, the same split as the main experiment.
        heat_team = [u for u in bank.users if user_number(u) % 2 != user_number(uid) % 2]
        out.append((uid, i, tr["R_c2w"][i], tr["C"][i], heat_team))
    return out


def summarize(csv_path, out_md=None):
    rows = list(csv.DictReader(open(csv_path, newline="")))
    by = defaultdict(list)
    for r in rows:
        by[(int(r["size"]), float(r["s"]), r["policy"])].append(r)
    lines = []
    for size in sorted({k[0] for k in by}):
        uni = [(float(r["n_view"]), float(r["ms"])) for k, g in by.items() if k[0] == size and k[2] in ("uniform", "full")
               for r in g if r["ms"] != "nan"]
        if len(uni) < 2:
            continue
        # Fit a straight line, time = fixed cost + cost per Gaussian, over all plain CLoD-GS renders at this size.
        n, ms = np.array(uni).T
        b, a = np.polyfit(n, ms, 1)
        lines.append(f"\n### {size} x {size}\n")
        lines.append(f"Plain CLoD-GS render time is about {a:.1f} ms + {b * 1e5:.2f} ms per 100k Gaussians in view "
                     f"(straight-line fit over every uniform render).\n")
        lines.append("| s | In view, uniform | Uniform ms | Same budget ms | Same budget: extra time "
                     "| Equal quality: in view | Equal quality ms | Equal quality: time saved |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for s in sorted({k[1] for k in by if k[0] == size}):
            def med(pol, col="ms"):
                g = [float(r[col]) for r in by.get((size, s, pol), []) if r[col] != "nan"]
                return np.median(g) if g else float("nan")

            def paired(pol):
                """Median over moments of (this policy's ms / plain CLoD-GS's ms) for the SAME moment and s."""
                uni = {(r["user"], r["row"]): float(r["ms"]) for r in by.get((size, s, "uniform"), []) if r["ms"] != "nan"}
                g = [float(r["ms"]) / uni[(r["user"], r["row"])] for r in by.get((size, s, pol), [])
                     if r["ms"] != "nan" and (r["user"], r["row"]) in uni]
                return np.median(g) if g else float("nan")
            u, same, eq = med("uniform"), med("same"), med("equal")
            if s == 1:
                lines.append(f"| 1 (full) | {med('full', 'n_view') / 1e3:.0f}k | {med('full'):.2f} | | | | | |")
                continue
            r_same, r_eq = paired("same"), paired("equal")
            # (x == x) is False only for NaN, so missing numbers become empty cells.
            extra = f"{100 * (r_same - 1):+.0f}%" if r_same == r_same else ""
            saved = f"{100 * (1 - r_eq):.0f}%" if r_eq == r_eq else ""
            eq_n = f"{med('equal', 'n_view') / 1e3:.0f}k" if eq == eq else ""
            eq_ms = f"{eq:.2f}" if eq == eq else ""
            lines.append(f"| {s:g} | {med('uniform', 'n_view') / 1e3:.0f}k | {u:.2f} | {same:.2f} | {extra} "
                         f"| {eq_n} | {eq_ms} | {saved} |")
    # Second table, only for CSVs that logged tile work: why the same count can still take longer.
    if rows and rows[0].get("tiles") not in (None, ""):
        pair = defaultdict(dict)
        for r in rows:
            pair[(int(r["size"]), r["user"], float(r["s"]))][r["policy"]] = r
        lines.append("\n### Same number of Gaussians in view: how much more work GazeCLoD-GS's Gaussians make\n")
        lines.append("| Size | s | Extra time | Extra tile work | Avg. Gaussians over a pixel, plain / ours |")
        lines.append("|---|---|---|---|---|")
        for size in sorted({k[0] for k in pair}):
            for s in sorted({k[2] for k in pair if k[0] == size and k[2] != 1}):
                g = [v for k, v in pair.items() if k[0] == size and k[2] == s and "same" in v and "uniform" in v]
                if not g:
                    continue
                t = np.median([float(v["same"]["ms"]) / float(v["uniform"]["ms"]) for v in g])
                w = np.median([float(v["same"]["tiles"]) / float(v["uniform"]["tiles"]) for v in g])
                cu = np.median([float(v["uniform"]["cover"]) for v in g])
                co = np.median([float(v["same"]["cover"]) for v in g])
                lines.append(f"| {size} | {s:g} | {100 * (t - 1):+.1f}% | {100 * (w - 1):+.1f}% | {cu:.1f} / {co:.1f} |")
        lines.append("\nMedians over test moments of the per-moment ratio (GazeCLoD-GS / plain CLoD-GS). Tile work = sum over "
                     "drawn Gaussians of the 16x16 tiles each one touches.")
    sv = [float(r["sv_ms"]) for r in rows if r.get("sv_ms") not in (None, "", "nan")]
    if sv:
        lines.append(f"\nComputing every s_i (GazeCLoD-GS's only extra per-frame work): median {np.median(sv):.3f} ms.")
    lines.append("\nThe ms columns are medians over test moments. 'Extra time' and 'Time saved' are medians of each moment's "
                 "own ratio to plain CLoD-GS at the same s (paired, these are the numbers to quote). 'Time saved' uses the "
                 "equal-quality GazeCLoD-GS render and assumes the 512 x 512 equal-quality share carries over to this size.")
    text = "\n".join(lines)
    print(text)
    if out_md:
        open(out_md, "w").write(text + "\n")
        print(f"\nwrote {out_md}")


def main():
    ap = argparse.ArgumentParser(description="Render-time test at larger image sizes (see the top of this file).")
    ap.add_argument("-m", "--model", help="trained model folder (not needed with --summary)")
    ap.add_argument("--heat", help="heat .npz with per-user rows, 'a.npz+b.npz' sums files (gaze + head)")
    ap.add_argument("--scene", default="truck")
    ap.add_argument("--site", default="nthu")
    ap.add_argument("--eyenav", default="data/eyenavgs")
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--k", type=float, default=4.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 1536, 2048])
    ap.add_argument("--s", type=float, nargs="+", default=[2, 4, 8, 12, 16])
    ap.add_argument("--savings", default=None, help="s:share pairs, e.g. '8:0.23,12:0.30' (default: this scene's)")
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-users", type=int, default=0, help="only the first N viewers (quick test)")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--summary", help="only print the summary of this timing CSV and exit")
    args = ap.parse_args()

    if args.summary:
        summarize(args.summary, args.summary.replace(".csv", "_summary.md"))
        return
    if not args.model:
        sys.exit("-m is required")
    if not args.heat:
        sys.exit("--heat is required")
    # Turn "8:0.23,12:0.30" into {8.0: 0.23, 12.0: 0.30}.
    savings = args.savings or SAVINGS.get(args.scene, "")
    savings = {float(a): float(b) for a, b in (p.split(":") for p in savings.split(",") if p)}

    bank = HeatBank(args.heat)
    gs, _ = load_model(args.model, args.iteration)
    pipe = lod_pipe()
    bg = torch.zeros(3, device="cuda")
    moments = test_moments(bank, args.eyenav, args.site, args.scene)[: args.max_users or None]
    h_cache = {}  # there are only two teams, so each team's h is computed once
    fov = math.radians(args.fov)

    out_dir = os.path.join(args.model, "gaze_lod")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, f"timing_{args.tag}.csv")
    fields = ["size", "user", "row", "s", "policy", "s_base", "n_view", "ms", "sv_ms", "tiles", "cover"]
    fh = open(out_csv, "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=fields)
    writer.writeheader()
    print(f"{len(moments)} test moments x {len(args.sizes)} sizes x {len(args.s)} budgets. Savings used: {savings}")

    for size in args.sizes:
        torch.cuda.empty_cache()
        print(f"\n== {size} x {size}")
        for n_m, (uid, i, R, C, heat_team) in enumerate(moments):
            key = tuple(heat_team)
            if key not in h_cache:
                h_cache[key] = bank.h(heat_team, args.gamma)
            h = h_cache[key]
            cam = make_minicam(R, C, size, size, fov, fov)
            st = LodState(gs, cam)
            # The renders to time for this moment. Each job is (policy, s, s_base, Gaussians in view, knob).
            # "full" is the full-detail reference (s = 1).
            jobs = [("full", 1.0, 1.0, st.count(1.0), None)]
            for s in args.s:
                target = st.count(s)
                sb, n = match_budget(st, h, args.k, target, s)
                # uniform: plain CLoD-GS at s. same: GazeCLoD-GS with the same number of Gaussians in view.
                jobs.append(("uniform", s, s, target, None))
                jobs.append(("same", s, sb, n, s_vector(h, sb, args.k)[:, None]))
                # equal: GazeCLoD-GS with fewer Gaussians, just enough to match plain CLoD-GS's quality where people look.
                if s in savings:
                    sb2, n2 = match_budget(st, h, args.k, int(target * (1 - savings[s])), s)
                    jobs.append(("equal", s, sb2, n2, s_vector(h, sb2, args.k)[:, None]))
            times, work = defaultdict(list), {}
            try:
                with torch.no_grad():
                    # The jobs take turns inside each repeat, so any change in GPU clock speed hits all of them equally.
                    # The first --warmup rounds aren't counted, and each job keeps the median of the rest.
                    for rep in range(args.warmup + args.repeats):
                        for j, (pol, s, sb, n, sv) in enumerate(jobs):
                            ms, pkg = cuda_ms(lambda: render_rgb(cam, gs, pipe, bg, s=sv if sv is not None else s), keep=True)
                            if rep >= args.warmup:
                                times[j].append(ms)
                            if rep == args.warmup:  # same Gaussians every repeat, so measure coverage once
                                work[j] = screen_work(pkg["radii"], size)
                            del pkg
                    # Time the only extra work GazeCLoD-GS needs each frame: computing every s_i.
                    # (The budget search exists only to make the comparison fair.)
                    sv_ms = np.median([cuda_ms(lambda: s_vector(h, jobs[-1][2], args.k)) for _ in range(10)])
            except torch.cuda.OutOfMemoryError:
                print(f"  out of GPU memory at {size} x {size}, skipping this size")
                torch.cuda.empty_cache()
                break
            for j, (pol, s, sb, n, sv) in enumerate(jobs):
                writer.writerow({"size": size, "user": uid, "row": i, "s": s, "policy": pol,
                                 "s_base": round(float(sb), 4), "n_view": n,
                                 "ms": round(float(np.median(times[j])), 3), "sv_ms": round(float(sv_ms), 4),
                                 "tiles": round(work[j][0]), "cover": round(work[j][1], 3)})
            fh.flush()
            ju = max(j for j, job in enumerate(jobs) if job[0] == "uniform")
            print(f"  {n_m + 1}/{len(moments)} {uid}: full detail {np.median(times[0]):.1f} ms, "
                  f"uniform s={jobs[ju][1]:g} {np.median(times[ju]):.1f} ms", end="\r")
        print()
    fh.close()
    print(f"\nResults: {out_csv}")
    summarize(out_csv, out_csv.replace(".csv", "_summary.md"))


if __name__ == "__main__":
    main()
