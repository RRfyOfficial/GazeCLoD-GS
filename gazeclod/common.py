"""
Shared helpers for loading the trained CLoD-GS model and rendering it.
Everything here needs CUDA and the compiled rasterizer.
"""
import json
import math
import os
import sys
from argparse import Namespace  # noqa: F401  (needed to eval cfg_args)

import numpy as np
import torch

# Put the repo root on the path, so the CLoD-GS packages (scene, gaussian_renderer, utils) import.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gaussian_renderer import render  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from gazeclod.cam_utils import make_minicam  # noqa: E402

# Newer builds of the rasterizer take the spherical harmonics (SH) color terms in two separate parts.
# Older builds don't, so check which one is installed.
try:
    from diff_gaussian_rasterization import SparseGaussianAdam  # noqa: F401
    SEPARATE_SH = True
except Exception:
    SEPARATE_SH = False

# The constant that turns the first SH coefficient into a plain RGB color.
SH_C0 = 0.28209479177387814


def load_model(model_dir, iteration=30000):
    """Load the trained splat with every parameter frozen, since nothing here trains."""
    with open(os.path.join(model_dir, "cfg_args")) as f:
        cfg = eval(f.read())  # 3DGS saves its args as a Namespace(...) string
    gs = GaussianModel(cfg.sh_degree, enable_opacity_decay_train=True)
    gs.load_ply(os.path.join(model_dir, "point_cloud", f"iteration_{iteration}", "point_cloud.ply"))
    # Turn off gradients for every learned parameter.
    for name in ["_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation",
                 "_opacity", "_opacity_dis_decay"]:
        t = getattr(gs, name, None)
        if isinstance(t, torch.Tensor):
            t.requires_grad_(False)
    return gs, cfg


def lod_pipe():
    """The same render settings CLoD-GS's render.py uses: faded opacity plus distance culling."""
    return Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False,
                     antialiasing=False, enable_decay_opacity_render=True,
                     enable_distance_culling=True, opacity_threshold=0.005,
                     enable_view_distance=False)


def render_rgb(cam, gs, pipe, bg, s=1.0):
    # s is the LOD knob. It can be one number for the whole scene or one value per Gaussian.
    return render(cam, gs, pipe, bg, virtual_scale=s, separate_sh=SEPARATE_SH)


def render_colors(cam, gs, pipe, bg, colors, s=1.0):
    """Render with one fixed RGB color per Gaussian. colors is (N, 3) for ALL Gaussians."""
    # CLoD-GS's render() drops Gaussians with its LOD mask but passes override_color through as is.
    # So compute the same mask here and hand it only the colors of the Gaussians that survive.
    mask, _ = gs.get_lod_filter_mask(cam, pipe.enable_distance_culling,
                                     pipe.enable_view_distance, virtual_depth_scale=s,
                                     opacity_threshold=pipe.opacity_threshold)
    c = colors if mask is None else colors[mask]
    pkg = render(cam, gs, pipe, bg, override_color=c, virtual_scale=s, separate_sh=False)
    # Safety check that both masks agree, otherwise the colors would land on the wrong Gaussians.
    if mask is not None and pkg["points_used"] != int(mask.sum()):
        raise RuntimeError("LOD mask mismatch between render_colors and render()")
    return pkg


def base_colors(gs):
    """Each Gaussian's color without view effects (the first SH term), (N, 3) in [0, 1]."""
    return (0.5 + SH_C0 * gs._features_dc[:, 0, :]).clamp(0, 1)


def photo_cameras(model_dir, width=800, every=None, ids=None):
    """Cameras for the original training photos, resized to `width` pixels wide."""
    # 3DGS writes cameras.json with each photo's camera-to-world rotation and camera centre.
    with open(os.path.join(model_dir, "cameras.json")) as f:
        cams = json.load(f)
    # Optionally keep only some photos, by id or every n-th one.
    if ids is not None:
        cams = [c for c in cams if c["id"] in ids]
    elif every:
        cams = cams[::every]
    out = []
    for c in cams:
        # Field of view from the focal length in pixels.
        fovx = 2 * math.atan(c["width"] / (2 * c["fx"]))
        fovy = 2 * math.atan(c["height"] / (2 * c["fy"]))
        h = int(round(width * c["height"] / c["width"]))
        cam = make_minicam(np.array(c["rotation"]), np.array(c["position"]), width, h, fovx, fovy)
        cam.image_name = c["img_name"]
        out.append(cam)
    return out


def to_uint8(img_chw):
    # Renderer output (3, H, W) floats in [0, 1] to an (H, W, 3) 8-bit image.
    return (img_chw.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
