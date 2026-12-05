"""
The main experiment. For each test frame, render plain CLoD-GS ("uniform"), the
gaze knob and every control at the same Gaussian budget, and score each image
against the full-detail render, with extra focus on where the viewer looks.

Results go to <model>/gaze_lod/results_<tag>.csv, one row per frame, budget and
policy. The exact commands for the main runs are in run_e5.bat and run_e6.bat.
Example (truck, crowd heat of gaze + head, k = 4), from the repo root with the clodgs env active:
    python gazeclod/eval_gaze_lod.py -m output/truck_clod --scene truck --heat output/truck_clod/gaze_heat/heat_nthu_truck_mass_sig2.5.npz+output/truck_clod/gaze_heat/heat_nthu_truck_mass_head_sig2.5.npz --main-name combo --k 4 --no-shuffled --no-live --livemass --center 10 20 --fixed-heat photo=output/truck_clod/gaze_heat/heat_photos_truck.npz --tag e5
Print the summary table of an existing CSV:
    python gazeclod/eval_gaze_lod.py -m output/truck_clod --summary output/truck_clod/gaze_lod/results_e1.csv
"""
import argparse
import csv
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gazeclod import gaze_io as G  # noqa: E402
from gazeclod.cam_utils import angle_map, make_minicam, project_dir  # noqa: E402
from gazeclod.common import load_model, lod_pipe, render_colors, render_rgb  # noqa: E402
from gazeclod.heatmap import DensitySampler, MassSampler, fixation_rows  # noqa: E402
from gazeclod.lod_policy import (LodState, heat_to_h, match_budget, s_vector,  # noqa: E402
                                 shuffled, user_number)
from lpipsPyTorch.modules.lpips import LPIPS  # noqa: E402
from utils.loss_utils import create_window  # noqa: E402

# CSV columns. drawn_view = Gaussians kept in view (the budget), raster = Gaussians the rasterizer
# actually drew, drawn = Gaussians kept anywhere (CLoD-GS's points_used). fov = fovea, per = periphery.
FIELDS = ["fold", "user", "row", "t", "budget", "s", "policy", "k", "s_base",
          "drawn_view", "raster", "drawn", "drawn_frac", "ms",
          "mse_full", "mse_fov", "mse_per", "ssim_full", "ssim_fov", "ssim_per",
          "lpips_full", "lpips_fov", "fov_px", "gaze_ecc"]
# Rings around the viewer's real gaze in degrees (r0 = [0, 2.5), r1 = [2.5, 5), ...), so the error can be
# shown as a function of distance from where the viewer looks. r0 and r1 together are the 5 deg fovea.
RING_EDGES = [0.0, 2.5, 5.0, 10.0, 20.0, 30.0, 180.0]
FIELDS += [f"{m}_r{j}" for m in ("mse", "ssim") for j in range(len(RING_EDGES) - 1)]
MIN_FOV_PX = 50  # a region with fewer pixels than this gets NaN instead of a noisy score
PATCH = 64       # side of the square patch around the gaze for foveal LPIPS (LPIPS was trained on 64 x 64 patches)


# ---------------------------------------------------------------- metrics
_WIN = {}


def ssim_map(a, b):
    """SSIM for every pixel, (H, W). Same 11x11 window (sigma 1.5) as 3DGS."""
    # 3DGS only returns the mean SSIM. A per-pixel map lets us average it over any region (fovea, rings, ...).
    c = a.shape[0]
    if c not in _WIN:
        _WIN[c] = create_window(11, c).to(a.device).type_as(a)
    w = _WIN[c]
    a, b = a[None], b[None]
    # Local means, variances and covariance of the two images.
    mu1 = F.conv2d(a, w, padding=5, groups=c)
    mu2 = F.conv2d(b, w, padding=5, groups=c)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    s1 = F.conv2d(a * a, w, padding=5, groups=c) - mu1_sq
    s2 = F.conv2d(b * b, w, padding=5, groups=c) - mu2_sq
    s12 = F.conv2d(a * b, w, padding=5, groups=c) - mu12
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu12 + c1) * (2 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1 + s2 + c2))
    return m[0].mean(0)  # average over the color channels


def masked_mean(x, mask):
    if int(mask.sum()) < MIN_FOV_PX:
        return float("nan")
    return float(x[mask].mean())


def psnr(mse):
    # Images are in [0, 1], so the peak is 1 and PSNR = 10 log10(1 / MSE). (mse == mse) is False only for NaN.
    return 10 * math.log10(1.0 / max(mse, 1e-10)) if mse == mse else float("nan")


def timed_render(cam, gs, pipe, bg, s):
    # CUDA events time the GPU work itself, not just how long Python waited.
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    pkg = render_rgb(cam, gs, pipe, bg, s=s)
    end.record()
    torch.cuda.synchronize()
    return pkg, start.elapsed_time(end)


# ---------------------------------------------------------------- policies
class HeatBank:
    """
    All per-user heat of one heat file, kept in memory so the heat of any group is a quick sum.

    A path like "a.npz+b.npz" adds the files user by user. For example gaze + head mass heat, so every
    glance credits both where the eyes and where the head pointed. Mass heat sums to the same total per
    glance, so the two files are on the same scale.
    """

    def __init__(self, path):
        parts = path.split("+")
        z = np.load(parts[0])
        self.users = [str(u) for u in z["users"]]
        self.heat = z["heat"].astype(np.float32)
        for extra in parts[1:]:
            z2 = np.load(extra)
            if [str(u) for u in z2["users"]] != self.users:
                raise ValueError(f"{extra} has different users than {parts[0]}")
            self.heat = self.heat + z2["heat"]

    def raw(self, users):
        """Summed heat of these users, before turning it into h."""
        idx = [self.users.index(u) for u in users]
        return self.heat[idx].sum(0)

    def h(self, users, gamma):
        return heat_to_h(self.raw(users), gamma)


def build_policies(bank, heat_team, args, cross_bank, extra_banks=(), fixed_banks=(), blend_banks=()):
    # Each policy is (name, heat, k). Heat None means plain CLoD-GS. A string or a tuple means the heat
    # depends on the frame, so it is filled in later inside the frame loop.
    h_main = bank.h(heat_team, args.gamma)
    m = args.main_name
    # Plain CLoD-GS, and the main method: the knob driven by the other team's crowd heat.
    pols = [("uniform", None, 0.0), (f"{m}_k{args.k:g}", h_main, args.k)]
    # Other strengths k for the same heat (--k-sweep).
    for kk in args.k_sweep:
        if kk != args.k:
            pols.append((f"{m}_k{kk:g}", h_main, kk))
    # Control: the same heat values handed to random Gaussians.
    if not args.no_shuffled:
        pols.append((f"shuffled_k{args.k:g}", shuffled(h_main, seed=0), args.k))
    # Heat from a random group of n people out of the team, to see how many people are needed (--people).
    rng = np.random.default_rng(0)
    for n in args.people:
        if n >= len(heat_team):
            continue
        for r in range(args.repeats):
            subset = list(rng.choice(heat_team, n, replace=False))
            pols.append((f"gaze_n{n}_r{r}", bank.h(subset, args.gamma), args.k))
    # Other heat files of the same site with the same team split, for ablations (--extra-heat).
    for name, b in extra_banks:
        pols.append((f"{name}_k{args.k:g}", b.h(heat_team, args.gamma), args.k))
    # Heat from another site's crowd, all of its users (--cross-heat).
    if cross_bank is not None:
        pols.append((f"cross_k{args.k:g}", cross_bank.h(cross_bank.users, args.gamma), args.k))
    # A heat file used whole for both folds, like photo importance from photo_heat.py (--fixed-heat).
    for name, b in fixed_banks:  # whole file, same heat for both folds (no people in it to split)
        pols.append((f"{name}_k{args.k:g}", b.h(b.users, args.gamma), args.k))
    # Exploratory blend (--blend-heat, e6): crowd heat plus a whole-file heat. Each one is first scaled to
    # [0, 1] by its own 99th percentile with gamma 1, then they're added with equal weight and go through
    # the usual heat_to_h. This rule was fixed before the run.
    for name, b in blend_banks:  # crowd heat + a whole-file heat, equal weight after each one's own squeeze
        both = heat_to_h(bank.raw(heat_team), 1.0) + heat_to_h(b.raw(b.users), 1.0)
        pols.append((f"{m}+{name}_k{args.k:g}", heat_to_h(both, args.gamma), args.k))
    # Fixed foveation: protect a cone around the screen centre, no eye tracker and no crowd (--center).
    for w in args.center:
        pols.append((f"center{w:g}_k{args.k:g}", ("center", w), args.k))
    # A live eye tracker: mass heat from this viewer's own glance right now (--livemass).
    if args.livemass:
        pols.append((f"livemass_k{args.k:g}", "livemass", args.k))
    # The same idea with the older density formula, which turned out to be the weaker one.
    if not args.no_live:
        pols.append((f"live_k{args.k:g}", "live", args.k))
    # Ceiling: protect exactly the Gaussians that make up this viewer's foveal pixels in this frame.
    if not args.no_oracle:
        pols.append((f"oracle_k{args.k:g}", "oracle", args.k))
    return pols


def fovea_mass(cam, gs, pipe, bg, wpix):
    """Each Gaussian's share of the foveal pixels in the full-detail render, (N,) tensor."""
    # Same backward-pass trick as user_heat_mass in heatmap.py, but on the real 512 x 512 view.
    n = gs.get_xyz.shape[0]
    colors = torch.full((n, 3), 0.5, device="cuda", requires_grad=True)
    pkg = render_colors(cam, gs, pipe, bg, colors, 1.0)
    (g,) = torch.autograd.grad((pkg["render"][0] * wpix).sum(), colors)
    return g[:, 0].detach()


def center_heat(xyz, R_c2w, C, width_deg):
    """Fixed foveation heat, exp(-theta^2 / (2 w^2)) for every Gaussian, (N,) tensor."""
    # theta is the angle between the camera's forward axis and the direction to the Gaussian's centre.
    Rt = torch.tensor(np.asarray(R_c2w), dtype=torch.float32, device="cuda")
    Ct = torch.tensor(np.asarray(C), dtype=torch.float32, device="cuda")
    X = (xyz - Ct) @ Rt  # camera coordinates, +z forward (same as DensitySampler)
    z = X[:, 2]
    th = torch.acos((z / X.norm(dim=1).clamp_min(1e-8)).clamp(-1, 1))
    h = torch.exp(-th ** 2 / (2 * math.radians(width_deg) ** 2))
    # Zero heat behind the near plane (z <= 0.2), the same cut the rasterizer uses.
    return torch.where(z > 0.2, h, torch.zeros_like(h))


# ---------------------------------------------------------------- summary
def summarize(csv_path):
    rows = list(csv.DictReader(open(csv_path, newline="")))
    if not rows:
        print("empty CSV")
        return
    # Group the rows by budget s and policy.
    groups = defaultdict(list)
    for r in rows:
        groups[(float(r["s"]), r["policy"])].append(r)
    frames = len({(r["fold"], r["user"], r["row"]) for r in rows})
    print(f"\n{csv_path}: {frames} frames")
    print(f"{'s':>4} {'policy':<16} {'view k':>7} {'rast k':>7} {'all':>6} {'ms':>6} |"
          f" {'PSNR full':>9} {'fovea':>6} {'periph':>6} | {'SSIM fov':>8} | {'LPIPS full':>10} {'fov':>6} | {'fov win%':>8}")
    # Uniform's foveal error for every frame, so each policy can be compared with it frame by frame.
    uni = {}
    for (s, pol), g in sorted(groups.items()):
        if pol == "uniform":
            uni[s] = {(r["fold"], r["user"], r["row"]): float(r["mse_fov"]) for r in g}

    def col(g, key):
        return np.array([float(r[key]) for r in g])

    # Print uniform first within each budget, then the other policies by name.
    for (s, pol), g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1] != "uniform", kv[0][1])):
        pf = [psnr(m) for m in col(g, "mse_full")]
        pv = [psnr(m) for m in col(g, "mse_fov")]
        pp = [psnr(m) for m in col(g, "mse_per")]
        # Frames where this policy's foveal error beats uniform's (frames with a NaN fovea are skipped).
        wins = [float(r["mse_fov"]) < uni[s][(r["fold"], r["user"], r["row"])]
                for r in g if pol != "uniform" and float(r["mse_fov"]) == float(r["mse_fov"])
                and (r["fold"], r["user"], r["row"]) in uni.get(s, {})]
        win = f"{100 * np.mean(wins):7.0f}%" if wins else "       -"
        print(f"{s:4g} {pol:<16} {np.median(col(g, 'drawn_view')) / 1e3:7.1f} {np.median(col(g, 'raster')) / 1e3:7.1f}"
              f" {np.mean(col(g, 'drawn_frac')):6.1%} {np.median(col(g, 'ms')):6.2f} |"
              f" {np.nanmedian(pf):9.2f} {np.nanmedian(pv):6.2f} {np.nanmedian(pp):6.2f} |"
              f" {np.nanmedian(col(g, 'ssim_fov')):8.4f} |"
              f" {np.nanmedian(col(g, 'lpips_full')):10.4f} {np.nanmedian(col(g, 'lpips_fov')):6.4f} | {win}")
    print("Medians over frames. view k / rast k = thousands of Gaussians kept in view / actually rasterized,"
          " all = kept anywhere (CLoD-GS points_used) as a share of the model.")
    print("'fov win%' = share of frames where the policy's foveal error is below uniform's.")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--heat", help="NTHU heat .npz (per-user rows) from heatmap.py; 'a.npz+b.npz' sums files")
    ap.add_argument("--main-name", default="gaze", help="policy name prefix for the --heat file")
    ap.add_argument("--summary", help="only print the summary of this CSV and exit")
    ap.add_argument("--tag", default="e1", help="results file name: results_<tag>.csv")
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--eyenav", default="data/eyenavgs")
    ap.add_argument("--scene", default="truck")
    ap.add_argument("--site", default="nthu")
    ap.add_argument("--test-team", default="both", choices=["both", "even", "odd"])
    ap.add_argument("--s", type=float, nargs="+", default=[2, 4, 8, 12, 16], help="uniform scales = budgets")
    ap.add_argument("--budget", default="view", choices=["view", "global"],
                    help="match Gaussians in view (default) or CLoD-GS's global points_used")
    ap.add_argument("--k", type=float, default=2.0)
    ap.add_argument("--k-sweep", type=float, nargs="*", default=[])
    ap.add_argument("--people", type=int, nargs="*", default=[])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cross-heat", default=None, help="optional heat file from another site, all users")
    ap.add_argument("--extra-heat", nargs="*", default=[], metavar="NAME=PATH",
                    help="extra heat files of the same site, same team split (e.g. mass=...mass_sig2.5.npz)")
    ap.add_argument("--no-shuffled", action="store_true")
    ap.add_argument("--no-live", action="store_true", help="skip the one-glance live-gaze policy")
    ap.add_argument("--no-oracle", action="store_true", help="skip the foveal-content ceiling")
    ap.add_argument("--livemass", action="store_true",
                    help="add livemass_k<k>: one-glance MASS heat at this viewer's gaze right now")
    ap.add_argument("--center", type=float, nargs="*", default=[], metavar="DEG",
                    help="add center<DEG>_k<k>: fixed foveation, heat falls off with angle from the view's centre")
    ap.add_argument("--blend-heat", nargs="*", default=[], metavar="NAME=PATH",
                    help="add <main>+<name>_k<k>: team crowd heat + this whole-file heat, equal weight")
    ap.add_argument("--fixed-heat", nargs="*", default=[], metavar="NAME=PATH",
                    help="heat files used whole for both folds, e.g. photo=<...>/heat_photos_truck.npz")
    ap.add_argument("--sigma", type=float, default=2.5, help="live-gaze heat falloff in degrees")
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--fps", type=float, default=0.5, help="test fixations per second per viewer")
    ap.add_argument("--vmax", type=float, default=100.0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--fovea", type=float, default=5.0)
    ap.add_argument("--max-users", type=int, default=0, help="debug: viewers per fold")
    ap.add_argument("--max-frames", type=int, default=0, help="debug: frames per viewer, spread evenly")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.summary:
        summarize(args.summary)
        return
    if not args.heat:
        sys.exit("--heat is required")

    # Rows are written after every frame, so an interrupted run can pick up where it stopped with --resume.
    out_dir = os.path.join(args.model, "gaze_lod")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, f"results_{args.tag}.csv")
    done = set()
    if os.path.exists(out_csv):
        if not args.resume:
            sys.exit(f"{out_csv} exists. Use --resume to continue it or pick another --tag.")
        done = {(r["fold"], r["user"], r["row"]) for r in csv.DictReader(open(out_csv, newline=""))}
        print(f"Resuming: {len(done)} frames already done")
    new_file = not os.path.exists(out_csv)
    fh = open(out_csv, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    bank = HeatBank(args.heat)
    cross_bank = HeatBank(args.cross_heat) if args.cross_heat else None
    extra_banks = [(spec.split("=", 1)[0], HeatBank(spec.split("=", 1)[1])) for spec in args.extra_heat]
    fixed_banks = [(spec.split("=", 1)[0], HeatBank(spec.split("=", 1)[1])) for spec in args.fixed_heat]
    blend_banks = [(spec.split("=", 1)[0], HeatBank(spec.split("=", 1)[1])) for spec in args.blend_heat]
    # Split the viewers into odd- and even-numbered teams. One team's heat drives the knob and the other
    # team's viewers are the test, then the teams swap. So the crowd heat never includes the test viewer's own gaze.
    odd = [u for u in bank.users if user_number(u) % 2 == 1]
    even = [u for u in bank.users if user_number(u) % 2 == 0]
    folds = [("even", odd, even), ("odd", even, odd)]  # (test team name, heat team, test team)
    if args.test_team != "both":
        folds = [f for f in folds if f[0] == args.test_team]

    gs, _ = load_model(args.model, args.iteration)
    n_total = gs.get_xyz.shape[0]
    pipe = lod_pipe()
    bg = torch.zeros(3, device="cuda")
    ones = torch.ones((n_total, 3), device="cuda")
    lpips_net = LPIPS("alex", "0.1").cuda().eval()
    # Samplers for the per-frame live heats, on the same 48 px glance camera the crowd heat used.
    sampler = DensitySampler(gs, pipe, 48, args.sigma)
    msampler = MassSampler(gs, pipe, 48, args.sigma) if args.livemass else None
    xyz = gs.get_xyz.detach()
    W, fov = args.size, math.radians(args.fov)
    traces = {G.user_id(p): p for p in G.list_traces(args.eyenav, args.site, args.scene)}

    # warm up kernels so the first timings are not inflated
    tr0 = G.to_scene(G.load_trace(traces[bank.users[0]]))
    cam0 = make_minicam(tr0["R_c2w"][0], tr0["C"][0], W, W, fov, fov)
    for _ in range(3):
        timed_render(cam0, gs, pipe, bg, 1.0)

    t_start = time.time()
    for fold, heat_team, test_team in folds:
        pols = build_policies(bank, heat_team, args, cross_bank, extra_banks, fixed_banks, blend_banks)
        print(f"\nFold '{fold}': heat from {len(heat_team)} people, testing {len(test_team)} viewers. "
              f"Policies: {', '.join(p[0] for p in pols)}")
        # Test frames: the test viewers' real head poses, one moment every 2 s (--fps 0.5), skipping saccades.
        jobs = []
        for uid in test_team[: args.max_users or None]:
            tr = G.to_scene(G.load_trace(traces[uid]))
            rows, _ = fixation_rows(tr, args.fps, args.vmax)
            if args.max_frames and len(rows) > args.max_frames:
                rows = rows[np.linspace(0, len(rows) - 1, args.max_frames).astype(int)]  # spread over the session
            jobs += [(uid, tr, int(i)) for i in rows if (fold, uid, str(int(i))) not in done]
        for uid, tr, i in tqdm(jobs, desc=f"fold {fold}"):
            R, C, d = tr["R_c2w"][i], tr["C"][i], tr["gaze_d"][i]
            cam = make_minicam(R, C, W, W, fov, fov)
            st = LodState(gs, cam, budget=args.budget)
            # The reference is the full-detail render (s = 1). Every score says how close an image gets to it.
            with torch.no_grad():
                ref, _ = timed_render(cam, gs, pipe, bg, 1.0)
                alpha = render_colors(cam, gs, pipe, bg, ones, 1.0)["render"][0]
            # Only score pixels the reference actually covers, not the empty black background.
            content = alpha > 0.5
            # Fovea = pixels within 5 deg of this viewer's real gaze. Periphery = everything else.
            ang = torch.tensor(angle_map(R, d, W, fov), device="cuda")
            m_fov, m_per = content & (ang < args.fovea), content & (ang >= args.fovea)
            m_rings = [content & (ang >= lo) & (ang < hi) for lo, hi in zip(RING_EDGES[:-1], RING_EDGES[1:])]
            # The 64 x 64 patch around the gaze point for foveal LPIPS, kept inside the image.
            uv = project_dir(R, d, W, W, fov, fov)
            patch = None
            if uv is not None and 0 <= uv[0] < W and 0 <= uv[1] < W:
                x0 = int(min(max(round(uv[0]) - PATCH // 2, 0), W - PATCH))
                y0 = int(min(max(round(uv[1]) - PATCH // 2, 0), W - PATCH))
                patch = (slice(y0, y0 + PATCH), slice(x0, x0 + PATCH))
            ref_img = ref["render"]
            # The heats that depend on this frame: live tracker (density and mass), oracle and center.
            live_h = heat_to_h(sampler(R, C, d), args.gamma) if not args.no_live else None
            oracle_h = None
            if not args.no_oracle:
                wpix = torch.exp(-ang.float() ** 2 / (2 * args.sigma ** 2))
                oracle_h = heat_to_h(fovea_mass(cam, gs, pipe, bg, wpix), args.gamma)
            livemass_h = heat_to_h(msampler(R, C, d), args.gamma) if msampler is not None else None
            # gamma 1 for center, so the width W really is the width of the protected cone.
            center_h = {w: heat_to_h(center_heat(xyz, R, C, w), 1.0) for w in args.center}
            out_rows = []
            for s in args.s:
                # The budget: how many Gaussians plain CLoD-GS keeps in view at this s.
                target = st.count(s)
                for name, h, k in pols:
                    if isinstance(h, str):  # "live", "oracle" or "livemass", computed per frame
                        h = {"live": live_h, "oracle": oracle_h, "livemass": livemass_h}[h]
                    elif isinstance(h, tuple):  # ("center", width), computed per frame
                        h = center_h[h[1]]
                    if h is None:
                        # Uniform: one s for every Gaussian.
                        sb, n, sv_flat, sv = s, target, s, s
                    else:
                        # Find the s_base that keeps this policy at or under the budget, then build its knob.
                        sb, n = match_budget(st, h, k, target, s)
                        sv_flat = s_vector(h, sb, k)
                        sv = sv_flat[:, None]
                    n_global = st.count_global(sv_flat)
                    with torch.no_grad():
                        pkg, ms = timed_render(cam, gs, pipe, bg, sv)
                        img = pkg["render"]
                        err = ((img - ref_img) ** 2).mean(0)  # squared error per pixel
                        sm = ssim_map(img, ref_img)
                        # LPIPS wants images in [-1, 1].
                        lp_full = float(lpips_net(img[None] * 2 - 1, ref_img[None] * 2 - 1))
                        lp_fov = float("nan")
                        if patch is not None:
                            a = img[:, patch[0], patch[1]][None] * 2 - 1
                            b = ref_img[:, patch[0], patch[1]][None] * 2 - 1
                            lp_fov = float(lpips_net(a, b))
                    # Safety check: the renderer should keep exactly the Gaussians LodState predicted.
                    if pkg["points_used"] != n_global:
                        print(f"  warning: {name} kept {pkg['points_used']:,}, predicted {n_global:,}")
                    out_rows.append({
                        "fold": fold, "user": uid, "row": i, "t": round(tr["t_ms"][i] / 1000, 2),
                        "budget": args.budget, "s": s, "policy": name, "k": k, "s_base": round(float(sb), 4),
                        "drawn_view": n, "raster": int((pkg["radii"] > 0).sum()),
                        "drawn": pkg["points_used"], "drawn_frac": round(pkg["points_used"] / n_total, 5),
                        "ms": round(ms, 3),
                        "mse_full": masked_mean(err, content), "mse_fov": masked_mean(err, m_fov),
                        "mse_per": masked_mean(err, m_per),
                        "ssim_full": masked_mean(sm, content), "ssim_fov": masked_mean(sm, m_fov),
                        "ssim_per": masked_mean(sm, m_per),
                        "lpips_full": lp_full, "lpips_fov": lp_fov,
                        "fov_px": int(m_fov.sum()),
                        # How far the gaze sits from the head's forward direction, in degrees.
                        "gaze_ecc": round(float(np.degrees(np.arccos(np.clip(
                            np.dot(d / np.linalg.norm(d), R[:, 2]), -1, 1)))), 2),
                        **{f"mse_r{j}": masked_mean(err, m) for j, m in enumerate(m_rings)},
                        **{f"ssim_r{j}": masked_mean(sm, m) for j, m in enumerate(m_rings)},
                    })
            writer.writerows(out_rows)
            fh.flush()
    fh.close()
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min. Results: {out_csv}")
    summarize(out_csv)


if __name__ == "__main__":
    main()
