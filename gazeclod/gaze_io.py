"""
Load EyeNavGS eye-tracking recordings and move them into the world frame of
the trained splat.

How the mapping works was read from the EyeNavGS recorder code (their SIBR
fork, src/core/openxr/OpenXRRdrMode.cpp and OpenXRHMD.cpp).
"""
import csv
import glob
import os

import numpy as np

# The recorder already applies each scene's settings (rotation, scale, start position) before writing the CSV,
# so scene_setting.csv must not be applied again. All that's left is a 180 degree flip about X, from
# OpenXR (x right, y up, z back) to the 3DGS world (x right, y down, z forward).
M_FLIP = np.diag([1.0, -1.0, -1.0])
# OpenGL-style camera axes (look down -Z, y up) to COLMAP camera axes (look down +Z, y down).
GL_TO_CV = np.diag([1.0, -1.0, -1.0])

# Where each site's CSVs live inside the EyeNavGS download.
SITES = {
    "nthu": "nthu/{scene}/*_{scene}.csv",
    "rutgers": "rutgers/dataset/{scene}/*_{scene}.csv",
}


def quat_to_mat(q):
    """Quaternions (..., 4) in x, y, z, w order to rotation matrices (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def list_traces(eyenav_root, site, scene):
    """Paths of every participant CSV for one site and scene, sorted by user id."""
    paths = glob.glob(os.path.join(eyenav_root, SITES[site].format(scene=scene)))

    def user_num(p):
        name = os.path.basename(p).split("_")[0]  # "user12"
        return int("".join(c for c in name if c.isdigit()))

    return sorted(paths, key=user_num)


def user_id(path):
    # File names look like "user12_truck.csv".
    return os.path.basename(path).split("_")[0]


def load_trace(path, drop_invalid_gaze=True):
    """
    Read one participant's CSV. Returns a dict of numpy arrays with one entry per row:
      view (N,)                 0 = left eye, 1 = right eye (each headset frame has one row per eye)
      fov (N, 4)                left, right, down, up angles in radians
      pos (N, 3), quat (N, 4)   eye pose in the recorder's space, quaternion in x, y, z, w order
      gaze_pos, gaze_quat       gaze pose in the same space
      t_ms (N,)                 time since the recording started, in milliseconds
      valid (N,)                False where the headset logged no gaze
    """
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"empty trace: {path}")

    # The two sites order their columns differently (Rutgers puts GazePos before GazeQ, NTHU the other
    # way round), so every column is read by name.
    def col(*names):
        return np.array([[float(r[n]) for n in names] for r in rows], dtype=np.float64)

    tcol = "Timestamp" if "Timestamp" in rows[0] else "timestep"
    tr = {
        "view": col("ViewIndex")[:, 0].astype(int),
        "fov": col("FOV1", "FOV2", "FOV3", "FOV4"),
        "pos": col("PositionX", "PositionY", "PositionZ"),
        "quat": col("QuaternionX", "QuaternionY", "QuaternionZ", "QuaternionW"),
        "gaze_pos": col("GazePosX", "GazePosY", "GazePosZ"),
        "gaze_quat": col("GazeQX", "GazeQY", "GazeQZ", "GazeQW"),
        "t_ms": col(tcol)[:, 0],
    }
    # When eye tracking drops out, the recorder writes position (0, 0, 0) and rotation (0, 0, 0, 1).
    empty = (np.abs(tr["gaze_pos"]).sum(1) == 0) & (np.abs(tr["gaze_quat"][:, :3]).sum(1) == 0)
    tr["valid"] = ~empty
    if drop_invalid_gaze:
        tr = {k: v[~empty] for k, v in tr.items()}
    return tr


def to_scene(tr):
    """
    Move a loaded trace into the splat's world frame. Adds:
      C (N, 3)          eye centre
      R_c2w (N, 3, 3)   camera-to-world rotation in COLMAP axes (x right, y down, z forward), ready for 3DGS
      gaze_o (N, 3)     where the gaze ray starts
      gaze_d (N, 3)     gaze direction (unit length)
      head_fwd (N, 3)   the direction the head faces (unit length)
    """
    R_eye = quat_to_mat(tr["quat"])          # OpenXR eye pose, -Z = forward
    R_gaze = quat_to_mat(tr["gaze_quat"])    # the gaze rows share the eye pose's space
    out = dict(tr)
    out["C"] = tr["pos"] @ M_FLIP.T
    out["R_c2w"] = M_FLIP @ R_eye @ GL_TO_CV
    out["gaze_o"] = tr["gaze_pos"] @ M_FLIP.T
    # The gaze points along -Z of the gaze rotation. Checked on the data: -Z sits about 12 to 19 degrees
    # from head-forward, while +Z sits about 165 degrees away.
    fwd = np.array([0.0, 0.0, -1.0])
    out["gaze_d"] = (M_FLIP @ (R_gaze @ fwd)[..., None])[..., 0]
    out["head_fwd"] = (M_FLIP @ (R_eye @ fwd)[..., None])[..., 0]
    return out


def gaze_in_camera(scene_tr):
    """Gaze direction in each row's own camera frame (COLMAP axes, +z forward)."""
    R_w2c = np.transpose(scene_tr["R_c2w"], (0, 2, 1))
    return np.einsum("nij,nj->ni", R_w2c, scene_tr["gaze_d"])


def eccentricity_deg(scene_tr):
    """Angle in degrees between the gaze and head-forward, for each row."""
    c = np.clip((scene_tr["gaze_d"] * scene_tr["head_fwd"]).sum(1), -1.0, 1.0)
    return np.degrees(np.arccos(c))
