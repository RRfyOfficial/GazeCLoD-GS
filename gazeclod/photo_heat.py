"""
Photo importance: how much each Gaussian shows up in the scene's training photos,
with no people involved. It's the kind of importance score that splat pruning
papers use (LightGaussian, Mini-Splatting), and it's the no-people baseline the
crowd heat is compared against.

Writes <model>/gaze_heat/heat_photos_<scene>.npz, which eval_gaze_lod.py reads
with --fixed-heat photo=<file>. Run from the repo root with the clodgs env active:
    python gazeclod/photo_heat.py -m output/truck_clod --scene truck
    python gazeclod/photo_heat.py -m output/playroom_clod --scene playroom
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gazeclod.common import load_model, lod_pipe, photo_cameras, render_colors  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Blending-weight importance over the input photos (no people).")
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--scene", required=True, help="scene name for the output file, e.g. truck")
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--width", type=int, default=400, help="render width per photo (height keeps the aspect)")
    ap.add_argument("--s", type=float, default=1.0, help="LOD scale for the renders (1 = full detail)")
    args = ap.parse_args()

    gs, _ = load_model(args.model, args.iteration)
    pipe = lod_pipe()
    cams = photo_cameras(args.model, width=args.width)
    n = gs.get_xyz.shape[0]
    print(f"Loaded {n:,} Gaussians, {len(cams)} photo viewpoints at {args.width} px wide")

    colors = torch.full((n, 3), 0.5, device="cuda", requires_grad=True)
    bg = torch.zeros(3, device="cuda")
    heat = torch.zeros(n, device="cuda")
    t0 = time.time()
    for cam in tqdm(cams, desc="photos"):
        pkg = render_colors(cam, gs, pipe, bg, colors, args.s)
        img = pkg["render"][0]
        # Same backward-pass trick as the mass heat in heatmap.py, but every pixel counts the same.
        # The gradient gives each Gaussian's average blending weight over the photo's pixels.
        (g,) = torch.autograd.grad(img.sum() / img.numel(), colors)
        heat += g[:, 0]
    # Every photo counts the same.
    heat = (heat / len(cams)).cpu().numpy().astype(np.float32)

    # Saved like a heat file with a single "user" called photos, so HeatBank can read it.
    out_dir = os.path.join(args.model, "gaze_heat")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"heat_photos_{args.scene}.npz")
    np.savez(out, users=np.array(["photos"]), heat=heat[None], n_samples=np.array([len(cams)]),
             mode="photos", width=args.width, s=args.s)

    # Quick summary: what share of the Gaussians holds half, and 90%, of all the heat.
    pos = np.sort(heat[heat > 0])[::-1]
    share = np.cumsum(pos) / pos.sum() if pos.size else np.array([1.0])
    print(f"Done in {time.time() - t0:.0f} s. {100 * pos.size / n:.1f}% of Gaussians got some heat. "
          f"Half of all heat sits on {100 * (np.searchsorted(share, 0.5) + 1) / n:.2f}% of Gaussians, "
          f"90% on {100 * (np.searchsorted(share, 0.9) + 1) / n:.2f}%.")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
