"""
The per-Gaussian level-of-detail (LOD) knob driven by gaze heat, plus the fair
budget matching used in every comparison.

CLoD-GS has one global knob s for the whole scene. GazeCLoD-GS gives every
Gaussian i its own knob:
    s_i = max(1, s_base * exp(-k * h_i))
Here h_i is the crowd heat of Gaussian i (0 = nobody looked at it, 1 = looked at
a lot) and k sets how strongly heat protects detail. k = 0 is plain CLoD-GS.
"""
import math

import numpy as np
import torch

OPACITY_THRESHOLD = 0.005  # CLoD-GS default (PipelineParams.opacity_threshold)
TOPK_FALLBACK = 5000       # CLoD-GS keeps the top 5000 if fewer survive


def user_number(uid):
    # User ids look like "user12", so keep just the digits.
    return int("".join(c for c in str(uid) if c.isdigit()))


def split_teams(npz_path):
    """Split the users in a heat file into odd-numbered and even-numbered teams."""
    users = [str(u) for u in np.load(npz_path)["users"]]
    odd = [u for u in users if user_number(u) % 2 == 1]
    even = [u for u in users if user_number(u) % 2 == 0]
    return odd, even


def team_heat(npz_path, users):
    """Crowd heat of a group of users, plus the users that were found."""
    z = np.load(npz_path)
    sel = np.isin(z["users"], list(users))
    if not sel.any():
        raise ValueError(f"none of {users} are in {npz_path}")
    # Each user's heat is already averaged over their own glances, so the team heat is a plain sum.
    return z["heat"][sel].sum(0), [str(u) for u in z["users"][sel]]


def heat_to_h(H, gamma=0.5, q=0.99):
    """Turn raw heat into h in [0, 1] for every Gaussian."""
    H = torch.as_tensor(H, dtype=torch.float32, device="cuda")
    pos = H[H > 0]
    if pos.numel() == 0:
        return torch.zeros_like(H)
    # Divide by the 99th percentile of the positive heat, so a few very hot Gaussians don't squash everything else.
    # The quantile is taken on at most about a million samples, since torch.quantile can't handle huge tensors.
    ref = torch.quantile(pos[:: max(1, pos.numel() // 1_000_000)], q)
    # gamma < 1 lifts weak heat, so Gaussians that were looked at a little still get some protection.
    return (H / ref).clamp(0, 1) ** gamma


def shuffled(h, seed=0):
    """Control: the same heat values handed to random Gaussians."""
    # This keeps the heat just as uneven but throws away where people actually looked.
    g = torch.Generator().manual_seed(seed)
    return h[torch.randperm(h.numel(), generator=g).to(h.device)]


def s_vector(h, s_base, k):
    """Per-Gaussian knob s_i = max(1, s_base * exp(-k * h_i)), shape (N,)."""
    # Hot Gaussians get a smaller s_i, so they act as if the camera were closer and keep their detail.
    # The clamp at 1 means no Gaussian ever gets more detail than the full-detail reference (s = 1).
    return torch.clamp(s_base * torch.exp(-k * h), min=1.0)


class LodState:
    """
    CLoD-GS's keep or drop rule for one camera.

    Everything that doesn't depend on s is computed once in __init__, so trying
    many s values during budget matching is cheap. It follows
    GaussianModel.get_lod_filter_mask line by line.
    """

    def __init__(self, gs, cam, budget="view", margin=0.1):
        xyz = gs.get_xyz.detach()
        # d_i is each Gaussian's distance to the camera, divided by the scene size.
        centroid = torch.mean(xyz, dim=0)
        scene_scale = torch.mean(torch.norm(xyz - centroid, dim=1))
        self.d = (torch.norm(xyz - cam.camera_center, dim=1) / (scene_scale + 1e-6))
        # The fade's width comes from sigma_i, a value CLoD-GS learned for each Gaussian during training.
        self.var = 2 * torch.relu(gs._opacity_dis_decay.detach().reshape(-1)) ** 2 + 1e-6
        self.opacity = gs.get_opacity.detach().reshape(-1)

        # budget="view" counts only kept Gaussians whose centre is in front of the camera and on screen.
        # Those are the ones the rasterizer actually draws. budget="global" counts every kept Gaussian.
        self.inview = None
        if budget == "view":
            # 3DGS uses row vectors, so a point goes to camera space as [x, y, z, 1] @ world_view_transform.
            pv = torch.cat([xyz, torch.ones_like(xyz[:, :1])], 1) @ cam.world_view_transform
            z = pv[:, 2]
            # The field of view gets a 10% margin, so Gaussians right at the screen edge still count.
            tx = math.tan(cam.FoVx / 2) * (1 + margin)
            ty = math.tan(cam.FoVy / 2) * (1 + margin)
            self.inview = (z > 0.2) & (pv[:, 0].abs() < z * tx) & (pv[:, 1].abs() < z * ty)

    def keep(self, s):
        """Mask (N,) of the Gaussians CLoD-GS keeps at scale s (a float or a (N,) tensor)."""
        # The fade: alpha_i' = alpha_i * exp(-(d_i s)^2 / (2 ReLU(sigma_i)^2 + 1e-6)).
        scaled = self.d * s
        decay = torch.nan_to_num(torch.exp(-(scaled ** 2) / self.var), nan=0.0, posinf=1.0, neginf=0.0)
        faded = self.opacity * decay
        # A Gaussian is dropped once its faded opacity falls below 0.005 * s.
        mask = faded > OPACITY_THRESHOLD * s
        # Like CLoD-GS, never draw fewer than 5000 Gaussians. Keep the 5000 most opaque instead.
        if int(mask.sum()) < TOPK_FALLBACK:
            mask = torch.zeros_like(mask)
            mask[torch.topk(faded, min(TOPK_FALLBACK, faded.numel())).indices] = True
        return mask

    def count(self, s):
        """The budget count: kept Gaussians in view, or all kept ones for budget="global"."""
        m = self.keep(s)
        if self.inview is not None:
            m = m & self.inview
        return int(m.sum())

    def count_global(self, s):
        """All kept Gaussians. This matches points_used in CLoD-GS's render()."""
        return int(self.keep(s).sum())


def match_budget(state, h, k, target, s_start, iters=50):
    """
    Find the smallest s_base whose budget count is at most target.

    target is the count of plain CLoD-GS at s = s_start. Returns (s_base, count).
    """
    # At s_base = s_start every s_i is at most s_start, so the gaze version keeps at least as many Gaussians.
    # Raising s_base only ever drops Gaussians, so the count falls steadily and bisection works.
    lo, hi = s_start, s_start * 2.0
    # First keep doubling hi until it is under budget.
    while state.count(s_vector(h, hi, k)) > target:
        lo, hi = hi, hi * 2.0
        if hi > 1e6:
            break
    # Then bisect between lo (over budget) and hi (under budget), in log space.
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if state.count(s_vector(h, mid, k)) > target:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-5:
            break
    # Return hi, the side that is never over budget, so any tie goes to plain CLoD-GS.
    return hi, state.count(s_vector(h, hi, k))
