"""
Small camera helpers shared by the GazeCLoD-GS scripts.

Poses come from gaze_io.to_scene(). R_c2w is a camera-to-world rotation in the
COLMAP convention (x right, y down, z forward) and C is the camera centre.
"""
import math

import numpy as np


def focal(fov_rad, pixels):
    # Focal length in pixels for a given field of view.
    return pixels / (2.0 * math.tan(fov_rad / 2.0))


def project_dir(R_c2w, d, width, height, fovx, fovy):
    """
    Pixel (u, v) where a world-space direction d lands on the screen.
    Returns None if d points behind the camera.
    """
    # This treats d as starting at the camera. That's fine for gaze, since the eye is about 1 cm from the head camera.
    g = R_c2w.T @ d  # world direction to camera space
    if g[2] <= 1e-6:
        return None
    u = focal(fovx, width) * g[0] / g[2] + width / 2.0
    v = focal(fovy, height) * g[1] / g[2] + height / 2.0
    return u, v


def angle_map(R_c2w, d, size, fov):
    """Angle in degrees between each pixel's ray and the gaze direction, as a (size, size) array."""
    f = focal(fov, size)
    # One ray through the centre of every pixel, in camera space.
    u = np.arange(size) - (size - 1) / 2.0
    X, Y = np.meshgrid(u, u)
    rays = np.stack([X / f, Y / f, np.ones_like(X)], -1)
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    # The gaze direction in camera space.
    g = R_c2w.T @ d
    g /= np.linalg.norm(g)
    return np.degrees(np.arccos(np.clip(rays @ g, -1.0, 1.0)))


def make_minicam(R_c2w, C, width, height, fovx, fovy, znear=0.01, zfar=100.0):
    """A 3DGS MiniCam for any pose (needs CUDA and the repo imports)."""
    import torch
    from scene.cameras import MiniCam
    from utils.graphics_utils import getWorld2View2, getProjectionMatrix

    # 3DGS stores R as camera-to-world and T = -R^T C.
    R_c2w = np.asarray(R_c2w, dtype=np.float64)
    T = -R_c2w.T @ np.asarray(C, dtype=np.float64)
    # 3DGS keeps its matrices transposed (row vectors), so transpose to match.
    wv = torch.tensor(getWorld2View2(R_c2w, T)).transpose(0, 1).cuda()
    proj = getProjectionMatrix(znear=znear, zfar=zfar, fovX=fovx, fovY=fovy).transpose(0, 1).cuda()
    full = wv.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
    cam = MiniCam(width, height, fovy, fovx, znear, zfar, wv, full)
    # CLoD-GS's optional view-distance mode reads .R, and the exposure lookup reads .image_name.
    cam.R = R_c2w
    cam.T = T
    cam.image_name = "eyenavgs"
    return cam
