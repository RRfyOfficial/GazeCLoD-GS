"""
Sanity check: does the EyeNavGS gaze line up with the trained splat?

Renders the splat from one participant's recorded left-eye poses and draws a
red ring where they were looking. If the views look upright and the rings sit
on real things (the truck, wheels, signs, plants), the alignment works.

Run from the repo root, in the terminal where the clodgs env is active:
    python gazeclod/check_alignment.py -m output/truck_clod --scene truck --site nthu --user user10
    python gazeclod/check_alignment.py -m output/truck_clod --scene truck --site rutgers --user user102
Writes <model>/gaze_check/align_<site>_<user>.png
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gazeclod import gaze_io as G  # noqa: E402
from gazeclod.cam_utils import focal, make_minicam, project_dir  # noqa: E402
from gazeclod.common import load_model, lod_pipe, render_rgb  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True, help="e.g. output/truck_clod")
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--eyenav", default="data/eyenavgs")
    ap.add_argument("--scene", default="truck")
    ap.add_argument("--site", default="nthu", choices=list(G.SITES))
    ap.add_argument("--user", default=None, help="e.g. user10 (default: first user)")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--size", type=int, default=640, help="square image size in pixels")
    ap.add_argument("--fov", type=float, default=90.0, help="symmetric field of view in degrees")
    ap.add_argument("--s", type=float, default=1.0, help="CLoD virtual distance scale")
    args = ap.parse_args()

    # Find the participant's recording.
    paths = G.list_traces(args.eyenav, args.site, args.scene)
    if not paths:
        sys.exit(f"No traces found for {args.site}/{args.scene} under {args.eyenav}")
    if args.user:
        paths = [p for p in paths if G.user_id(p) == args.user]
        if not paths:
            sys.exit(f"{args.user} not found for {args.site}/{args.scene}")
    tr = G.load_trace(paths[0])
    if len(tr["view"]) == 0:
        sys.exit(f"{G.user_id(paths[0])} has no valid gaze rows, pick another --user")
    tr = G.to_scene(tr)
    user = G.user_id(paths[0])

    # How far the eyes point away from where the head faces. A few tens of degrees at most is normal.
    ecc = G.eccentricity_deg(tr)
    print(f"{args.site} {user}: {len(tr['view']) // 2} frames, "
          f"gaze-to-head angle median {np.median(ecc):.1f} deg, p95 {np.percentile(ecc, 95):.1f} deg")

    gs, _ = load_model(args.model, args.iteration)
    print(f"Loaded {gs.get_xyz.shape[0]:,} Gaussians")
    pipe = lod_pipe()
    bg = torch.zeros(3, device="cuda")
    W = H = args.size
    fov = np.radians(args.fov)
    # Ring radius in pixels for 2.5 degrees, about the size of the fovea.
    ring = focal(fov, W) * np.tan(np.radians(2.5))

    # Pick evenly spaced moments from the left eye's rows.
    left = np.where(tr["view"] == 0)[0]
    picks = left[np.linspace(0, len(left) - 1, args.frames).astype(int)]
    tiles = []
    for i in picks:
        cam = make_minicam(tr["R_c2w"][i], tr["C"][i], W, H, fov, fov)
        with torch.no_grad():
            pkg = render_rgb(cam, gs, pipe, bg, s=args.s)
        img = (pkg["render"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        im = Image.fromarray(img)
        d = ImageDraw.Draw(im)
        # Draw the ring and a dot where the gaze lands on screen.
        uv = project_dir(tr["R_c2w"][i], tr["gaze_d"][i], W, H, fov, fov)
        if uv is not None:
            u, v = uv
            d.ellipse([u - ring, v - ring, u + ring, v + ring], outline=(255, 40, 40), width=3)
            d.ellipse([u - 3, v - 3, u + 3, v + 3], fill=(255, 40, 40))
        used = pkg.get("points_used", 0)
        d.rectangle([0, 0, W, 22], fill=(0, 0, 0))
        d.text((6, 5), f"{args.site} {user}  t={tr['t_ms'][i] / 1000:.1f}s  "
                       f"drawn {used:,} Gaussians", fill=(255, 255, 255))
        tiles.append(im)

    # Lay the frames out three per row.
    cols = 3
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * W, rows * H), "black")
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * W, (k // cols) * H))
    out_dir = os.path.join(args.model, "gaze_check")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"align_{args.site}_{user}.png")
    sheet.save(out)
    print("Saved", out)


if __name__ == "__main__":
    main()
