"""
Figures for the e5 / e6 comparisons: GazeCLoD-GS against the other ways to choose which Gaussians to protect.

Only needs numpy and matplotlib (no GPU). Run from the repo root:
    python gazeclod/plot_baselines.py
Writes, next to --out:
    <out>_methods.png   median gain over CLoD-GS where people look and over the whole frame, per method
    <out>_rings.png     median gain by distance from where the viewer looks, per method
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats_people import compare, load  # noqa: E402

# Each method: (policy name, which results file has it, label, color, line style).
# Colors are fixed per method and checked for colorblind separation. The blend reuses
# GazeCLoD-GS's blue with a dashed line or hatched bar, since it is GazeCLoD-GS plus photo importance.
METHODS = [
    ("combo_k4", "e5", "GazeCLoD-GS (crowd gaze + head)", "#257de0", "-"),
    ("combo+photo_k4", "e6", "Crowd + photo blend (exploratory)", "#257de0", "--"),
    ("photo_k4", "e5", "Photo importance (no people)", "#008a17", "-"),
    ("livemass_k4", "e5", "Live eye tracker (this viewer, now)", "#f2a600", "-"),
    ("center10_k4", "e5", "Fixed foveation (screen center, 10°)", "#ec4647", "-"),
]
RING_LABELS = ["0–2.5°", "2.5–5°", "5–10°", "10–20°", "20–30°", "30°+"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def ring_gains(data, pol, s):
    """Median gain over uniform (dB) in each ring around the gaze, paired per frame."""
    out = []
    for j in range(len(RING_LABELS)):
        g = []
        for key, r in data[pol].items():
            u = data["uniform"].get(key)
            if key[3] != s or u is None:
                continue
            a, b = float(r[f"mse_r{j}"]), float(u[f"mse_r{j}"])
            if a == a and b == b:  # skip rings with too few pixels in this frame (NaN)
                g.append(10 * np.log10(max(b, 1e-10) / max(a, 1e-10)))
        out.append(np.median(g) if g else np.nan)
    return np.array(out)


def style(plt, report):
    # --report draws the smaller versions used in the written report: smaller fonts and marks, no titles.
    fonts = {"font.size": 9, "legend.fontsize": 8.5} if report else {"font.size": 10.5}
    plt.rcParams.update({**fonts, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "xtick.color": TEXT2, "ytick.color": TEXT2,
                         "axes.labelcolor": TEXT, "text.color": TEXT})


def methods_figure(files, s, out, boot, report=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt, report)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.8) if report else (11, 5.6), sharey=True)
    for r, scene in enumerate(files):
        for c, region in enumerate(("fov", "full")):
            ax = axes[r][c]
            ax.grid(True, axis="x", color=GRID, linewidth=1)
            ax.set_axisbelow(True)
            for i, (pol, tag, label, color, ls) in enumerate(METHODS):
                st = compare(files[scene][tag], pol, "uniform", float(s), region, boot, 0)
                y = len(METHODS) - 1 - i
                ax.barh(y, st["median"], height=0.62, color=color if ls == "-" else "white",
                        edgecolor=color, hatch=None if ls == "-" else "////", linewidth=1.5)
                # Whisker = 95% range when whole viewers are resampled.
                ax.plot([st["lo"], st["hi"]], [y, y], color=TEXT, linewidth=1.2)
                x = st["median"]
                lab = "0.0" if abs(x) < 0.05 else f"{x:+.1f}"  # no "-0.0"
                if report:
                    lab = lab.replace("-", "\u2212")  # a real minus sign
                ax.text(x + (0.4 if x >= 0 else -0.4), y + 0.36, lab, va="center",
                        ha="left" if x >= 0 else "right", fontsize=7.5 if report else 9, color=TEXT)
            ax.axvline(0, color="#555555", linewidth=1)
            ax.set_yticks(range(len(METHODS)))
            ax.set_yticklabels([m[2] for m in METHODS][::-1])
            if r == 0:
                first = "Where people look (within 5°)" if report else "Where the viewer looks (within 5°)"
                ax.set_title([first, "Whole frame"][c], loc="left", fontweight="bold")
            if r == 1:
                if report:
                    ax.set_xlabel("Median PSNR gain over CLoD-GS (dB)", fontsize=8.5)
                else:
                    ax.set_xlabel("Median PSNR gain over plain CLoD-GS (dB)")
            ax.text(0.99, 0.04, scene.capitalize(), transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=9 if report else 11, fontweight="bold", color=TEXT2)
        # Same x range on both rows of a column, so the two scenes compare directly.
    for c in range(2):
        lo = min(axes[r][c].get_xlim()[0] for r in range(2))
        hi = max(axes[r][c].get_xlim()[1] for r in range(2))
        for r in range(2):
            axes[r][c].set_xlim(lo - 0.8, hi + 0.8)
    if report:
        fig.tight_layout()
    else:
        fig.suptitle(f"Same number of Gaussians in view, budget s = {s:g}. Bars are medians over 721 test frames per scene, "
                     "whiskers the 95% range over viewers.", x=0.01, ha="left", fontsize=10.5, color=TEXT2)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out + "_methods.png", dpi=200)
    print(f"wrote {out}_methods.png")


def rings_figure(files, s, out, report=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt, report)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6) if report else (11, 4.4), sharey=True)
    lw, ms, mew = (1.6, 4.5, 0.8) if report else (2, 7, 1.2)
    x = np.arange(len(RING_LABELS))
    handles = {}
    for c, scene in enumerate(files):
        ax = axes[c]
        ax.grid(True, axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.axhline(0, color="#555555", linewidth=1)
        for pol, tag, label, color, ls in METHODS:
            y = ring_gains(files[scene][tag], pol, float(s))
            (h,) = ax.plot(x, y, color=color, linestyle=ls, linewidth=lw, marker="o", markersize=ms,
                           markeredgecolor="white", markeredgewidth=mew, label=label)
            handles.setdefault(label, h)
        ax.set_xticks(x)
        ax.set_xticklabels(RING_LABELS)
        ax.set_xlabel("Distance from where the viewer looks")
        ax.set_title(scene.capitalize(), loc="left", fontweight="bold")
        if c == 0:
            ax.set_ylabel("Median PSNR gain (dB)" if report else "Median PSNR gain over plain CLoD-GS (dB)")
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=2 if report else 3, frameon=False)
    if report:
        fig.tight_layout(rect=(0, 0.25, 1, 1))
    else:
        fig.suptitle(f"Where the gain lands, budget s = {s:g} (0 = plain CLoD-GS at the same number of Gaussians in view)",
                     x=0.01, ha="left", fontsize=10.5, color=TEXT2)
        fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(out + "_rings.png", dpi=200)
    print(f"wrote {out}_rings.png")


def main():
    ap = argparse.ArgumentParser(description="Figures for the e5 / e6 comparisons.")
    ap.add_argument("--s", type=float, default=12.0, help="budget to plot")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap draws for the whiskers")
    ap.add_argument("--out", default="output/figures/baselines", help="output path without extension")
    ap.add_argument("--report", action="store_true", help="smaller versions with no titles, as used in the report")
    args = ap.parse_args()

    # The results files for each scene, read once.
    files = {scene: {tag: load(f"output/{scene}_clod/gaze_lod/results_{tag}.csv") for tag in ("e5", "e6")}
             for scene in ("truck", "playroom")}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    methods_figure(files, args.s, args.out, args.boot, args.report)
    rings_figure(files, args.s, args.out, args.report)


if __name__ == "__main__":
    main()
