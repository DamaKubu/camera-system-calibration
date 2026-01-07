"""live_motion_voxel_raycast_3cam.py

C++-style voxel accumulation using fixed multi-camera poses.

This is a more "ray-voxel" approach than the blob-triangulation scripts:
- For each camera, build a motion mask (background EMA + flicker/illumination compensation).
- Sample a limited number of motion pixels.
- For each sampled pixel, convert pixel -> ray in camera coordinates.
- Transform ray to world (camera0 frame) using precomputed camera poses.
- Walk the ray through a 3D voxel grid (simple DDA stepping) and increment voxel hits.

Inputs:
- Camera intrinsics from YAML (cam0.yaml, cam1.yaml, cam2.yaml)
- Fixed camera poses from JSON (calibration_output/tri_cam_poses.json)

Outputs:
- Session folder under calibration_output/motion_voxel_raycast/<timestamp>/
  - voxels.json  (sparse voxel indices + counts)
  - stats.json   (settings, counters)
  - snapshot_*.png (optional)

Controls:
- q : quit (saves session)
- r : reset background + clear voxels
- s : save snapshot

Notes:
- This is CPU-only and can get heavy fast. It intentionally subsamples motion pixels.
- World frame is camera0 coordinates (from tri_cam_poses.json).

"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np


# -------------------------
# Settings (tune here)
# -------------------------

CAMERA_BACKENDS: "tuple[int, ...]" = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)

# Motion detection
USE_RUNNING_BACKGROUND = True
BG_ALPHA = 0.02

FLICKER_COMPENSATE = True
FLICKER_TARGET_MEAN = 100.0
FLICKER_MEAN_ALPHA = 0.05
FLICKER_SCALE_CLIP = (0.6, 1.6)

ILLUM_SHIFT_COMPENSATE = True
ILLUM_SHIFT_MODE = "col"  # 'global'|'row'|'col' ; 'col' is good for vertical banding

AUTO_THRESHOLD_SIGMA = 4.0
MIN_DIFF_THRESHOLD = 8
MAX_DIFF_THRESHOLD = 50

MORPH_KERNEL_SIZE = 3
MORPH_OPEN_ITERS = 0
MORPH_CLOSE_ITERS = 1
MIN_MOTION_AREA_PX = 20

# Ray sampling (CPU-friendly defaults)
MAX_RAYS_PER_CAM_PER_FRAME = 220
RAY_SAMPLE_STRIDE = 4  # additional downsample of nonzero pixel list

# Voxel volume (in camera0/world frame)
VOXEL_SIZE_M = 0.03
WORLD_BOUNDS_MIN = (-0.5, -0.5, 0.0)  # meters
WORLD_BOUNDS_MAX = (7.5, 7.5, 4.0)  # meters

# Ray traversal
RAY_STEP_VOXELS = 1  # step size in voxels (1 = visit each voxel along the ray)
MAX_RAY_LENGTH_M = 5.0

# UI
WINDOW = "3-Cam Motion Voxel Raycast (q quit, r reset, s snapshot)"
SHOW_MASKS = True
SHOW_OVERLAY = True
MASK_OVERLAY_ALPHA = 0.45
SAVE_SNAPSHOTS = True

# Some Windows camera backends return swapped (portrait) frames for certain devices.
# Disabled by default because you said the laptop flip is wrong direction.
AUTO_ROTATE_SWAPPED = False

# Processing resolution (downscale for speed). This is separate from capture resolution.
PROC_WIDTH = 240
PROC_HEIGHT = 180

# Recording + point estimate
MAX_TRACE_SAMPLES = 2000

OUT_ROOT = Path("calibration_output") / "motion_voxel_raycast"


# -------------------------
# Calibration loading
# -------------------------


@dataclass
class CameraCalib:
    model: str  # 'pinhole' or 'fisheye'
    K: np.ndarray
    D: np.ndarray
    K_new: Optional[np.ndarray] = None


def _scale_K(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64).copy()
    K[0, 0] *= float(sx)
    K[1, 1] *= float(sy)
    K[0, 2] *= float(sx)
    K[1, 2] *= float(sy)
    return K


def _scale_calib(calib: CameraCalib, sx: float, sy: float) -> CameraCalib:
    return CameraCalib(
        model=str(calib.model),
        K=_scale_K(calib.K, sx, sy),
        D=np.asarray(calib.D, dtype=np.float64),
        K_new=None if calib.K_new is None else _scale_K(calib.K_new, sx, sy),
    )


def _mask_centroid(mask: np.ndarray, max_points: int = 1500) -> Optional[Tuple[float, float]]:
    """Fast centroid estimate from nonzero pixels."""

    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    if xs.size > int(max_points):
        sel = np.random.choice(xs.size, size=int(max_points), replace=False)
        xs = xs[sel]
        ys = ys[sel]
    return float(np.mean(xs)), float(np.mean(ys))


def _triangulate_rays(origins: np.ndarray, dirs: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
    """Least-squares intersection of multiple rays.

    Each ray i: X = o_i + t_i d_i.
    Solve: minimize sum ||(I - d d^T)(X - o)||^2.
    Returns (X_world[3], rms_error_m).
    """

    origins = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    dirs = np.asarray(dirs, dtype=np.float64).reshape(-1, 3)
    if origins.shape[0] < 2:
        return None

    n = np.linalg.norm(dirs, axis=1)
    good = n > 1e-9
    origins = origins[good]
    dirs = dirs[good] / n[good][:, None]
    if origins.shape[0] < 2:
        return None

    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros((3,), dtype=np.float64)
    for o, d in zip(origins, dirs):
        P = np.eye(3, dtype=np.float64) - np.outer(d, d)
        A += P
        b += P @ o

    if abs(float(np.linalg.det(A))) < 1e-12:
        return None

    X = np.linalg.solve(A, b)

    # RMS distance from X to each ray
    errs = []
    for o, d in zip(origins, dirs):
        v = X - o
        perp = v - d * float(np.dot(v, d))
        errs.append(float(np.linalg.norm(perp)))
    rms = float(np.sqrt(np.mean(np.square(errs)))) if errs else 0.0
    return X, rms


def _fs_read_mat(fs: cv2.FileStorage, *keys: str) -> Optional[np.ndarray]:
    for k in keys:
        node = fs.getNode(k)
        if not node.empty():
            m = node.mat()
            if m is not None and m.size != 0:
                return np.array(m, dtype=np.float64)
    return None


def _fs_read_str(fs: cv2.FileStorage, *keys: str) -> Optional[str]:
    for k in keys:
        node = fs.getNode(k)
        if not node.empty():
            s = node.string()
            if s:
                return str(s)
    return None


def load_calibration_yaml(path: Path) -> CameraCalib:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise RuntimeError(f"Failed to open YAML: {path}")
    try:
        model = (_fs_read_str(fs, "model", "camera_model") or "pinhole").strip().lower()
        K = _fs_read_mat(fs, "K", "camera_matrix", "cameraMatrix")
        if K is None:
            raise RuntimeError(f"Missing K in {path}")
        D = _fs_read_mat(fs, "D", "dist_coeffs", "distCoeffs", "distortion_coefficients")
        if D is None:
            D = np.zeros((5, 1), dtype=np.float64)
        K_new = _fs_read_mat(fs, "K_new", "Knew", "new_camera_matrix", "newCameraMatrix")
        return CameraCalib(model=model, K=np.array(K, dtype=np.float64), D=np.array(D, dtype=np.float64), K_new=None if K_new is None else np.array(K_new, dtype=np.float64))
    finally:
        fs.release()


def load_tri_cam_poses(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (R0,t0,R1,t1,R2,t2) but with R0=I,t0=0 always."""
    obj = json.loads(path.read_text(encoding="utf-8"))

    def rt(key: str) -> Tuple[np.ndarray, np.ndarray]:
        d = obj[key]
        R = np.array(d["R"], dtype=np.float64).reshape(3, 3)
        t = np.array(d["t_m"], dtype=np.float64).reshape(3, 1)
        return R, t

    R0, t0 = np.eye(3, dtype=np.float64), np.zeros((3, 1), dtype=np.float64)
    R1, t1 = rt("camera1_in_cam0")
    R2, t2 = rt("camera2_in_cam0")
    return R0, t0, R1, t1, R2, t2


# -------------------------
# Motion + flicker helpers
# -------------------------


class FlickerCompensator:
    def __init__(self, target_mean: float, alpha: float, clip: Tuple[float, float]):
        self.target_mean = float(target_mean)
        self.alpha = float(alpha)
        self.clip = (float(clip[0]), float(clip[1]))
        self._ema_mean: Optional[float] = None

    def apply(self, gray: np.ndarray) -> np.ndarray:
        if gray.size == 0:
            return gray
        m = float(np.mean(gray))
        if self._ema_mean is None:
            self._ema_mean = m
        else:
            self._ema_mean = (1.0 - self.alpha) * float(self._ema_mean) + self.alpha * m

        denom = max(1e-6, float(self._ema_mean))
        s = float(self.target_mean) / denom
        s = float(np.clip(s, self.clip[0], self.clip[1]))
        out = np.clip(gray.astype(np.float32) * s, 0, 255).astype(np.uint8)
        return out


def _absdiff_illum_comp(a: np.ndarray, b: np.ndarray, mode: str) -> np.ndarray:
    aa = a.astype(np.int16)
    bb = b.astype(np.int16)
    d = (aa - bb)

    if not ILLUM_SHIFT_COMPENSATE:
        return np.abs(d).astype(np.uint8)

    mode = (mode or "global").lower()
    if mode == "global":
        shift = int(np.median(d))
        d = d - shift
    elif mode == "row":
        shift = np.median(d, axis=1).astype(np.int16)
        d = d - shift[:, None]
    elif mode == "col":
        shift = np.median(d, axis=0).astype(np.int16)
        d = d - shift[None, :]

    return np.clip(np.abs(d), 0, 255).astype(np.uint8)


def _auto_threshold(diff: np.ndarray) -> int:
    v = diff.reshape(-1).astype(np.float32)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    sigma = 1.4826 * mad
    thr = int(round(med + AUTO_THRESHOLD_SIGMA * sigma))
    return int(np.clip(thr, MIN_DIFF_THRESHOLD, MAX_DIFF_THRESHOLD))


def _morph(mask: np.ndarray) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE))
    out = mask
    if MORPH_OPEN_ITERS > 0:
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k, iterations=int(MORPH_OPEN_ITERS))
    if MORPH_CLOSE_ITERS > 0:
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k, iterations=int(MORPH_CLOSE_ITERS))
    return out


def _largest_cc_ok(mask: np.ndarray) -> bool:
    # Much faster than contours; good enough as a gate.
    return int(cv2.countNonZero(mask)) >= int(MIN_MOTION_AREA_PX)


# -------------------------
# Rays + voxels
# -------------------------


def _pixel_to_ray_cam(u: float, v: float, calib: CameraCalib) -> np.ndarray:
    """Return unit ray direction in camera coordinates."""
    if calib.model.startswith("fish"):
        Kp = calib.K_new if calib.K_new is not None else calib.K
        pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
        und = cv2.fisheye.undistortPoints(pts, calib.K, calib.D, R=np.eye(3), P=Kp).reshape(2)
        uu, vv = float(und[0]), float(und[1])
        fx, fy = float(Kp[0, 0]), float(Kp[1, 1])
        cx, cy = float(Kp[0, 2]), float(Kp[1, 2])
    else:
        fx, fy = float(calib.K[0, 0]), float(calib.K[1, 1])
        cx, cy = float(calib.K[0, 2]), float(calib.K[1, 2])
        uu, vv = float(u), float(v)

    x = (uu - cx) / fx
    y = (vv - cy) / fy
    d = np.array([x, y, 1.0], dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return d / n


def _pixels_to_rays_cam(us: np.ndarray, vs: np.ndarray, calib: CameraCalib) -> np.ndarray:
    """Vectorized pixel->ray.

    us,vs are 1D arrays of same length in pixel coordinates.
    Returns (N,3) unit direction vectors in camera coordinates.
    """

    us = np.asarray(us, dtype=np.float64).reshape(-1)
    vs = np.asarray(vs, dtype=np.float64).reshape(-1)
    if us.size == 0:
        return np.zeros((0, 3), dtype=np.float64)

    if calib.model.startswith("fish"):
        Kp = calib.K_new if calib.K_new is not None else calib.K
        pts = np.stack([us, vs], axis=1).reshape(-1, 1, 2)
        und = cv2.fisheye.undistortPoints(pts, calib.K, calib.D, R=np.eye(3), P=Kp).reshape(-1, 2)
        uu = und[:, 0]
        vv = und[:, 1]
        fx, fy = float(Kp[0, 0]), float(Kp[1, 1])
        cx, cy = float(Kp[0, 2]), float(Kp[1, 2])
    else:
        fx, fy = float(calib.K[0, 0]), float(calib.K[1, 1])
        cx, cy = float(calib.K[0, 2]), float(calib.K[1, 2])
        uu = us
        vv = vs

    x = (uu - cx) / fx
    y = (vv - cy) / fy
    dirs = np.stack([x, y, np.ones_like(x)], axis=1)
    n = np.linalg.norm(dirs, axis=1)
    n = np.maximum(n, 1e-12)
    dirs = dirs / n[:, None]
    return dirs.astype(np.float64)


def _ray_to_world(ray_cam: np.ndarray, R_wc: np.ndarray) -> np.ndarray:
    # If p_world = R_wc * p_cam + t_wc, then dir_world = R_wc * dir_cam.
    return (R_wc @ ray_cam.reshape(3, 1)).reshape(3)


def _inside_bounds(p: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> bool:
    return bool(np.all(p >= bmin) and np.all(p <= bmax))


def _dda_cast(
    origin: np.ndarray,
    direction: np.ndarray,
    voxel_size: float,
    bmin: np.ndarray,
    bmax: np.ndarray,
    max_len: float,
    hits: Dict[Tuple[int, int, int], int],
) -> None:
    """Very simple stepping: march along ray in voxel-sized steps and increment voxels."""

    vs = float(voxel_size)
    direction = np.asarray(direction, dtype=np.float64)
    n = float(np.linalg.norm(direction))
    if n < 1e-9:
        return
    direction = direction / n

    steps = int(max(1, np.floor(float(max_len) / vs)))
    step = direction * (vs * float(RAY_STEP_VOXELS))

    p = np.asarray(origin, dtype=np.float64)
    for _ in range(steps):
        p = p + step
        if not _inside_bounds(p, bmin, bmax):
            continue
        ix = int(np.floor((p[0] - bmin[0]) / vs))
        iy = int(np.floor((p[1] - bmin[1]) / vs))
        iz = int(np.floor((p[2] - bmin[2]) / vs))
        key = (ix, iy, iz)
        hits[key] = int(hits.get(key, 0) + 1)


def _dda_cast_batch(
    origin: np.ndarray,
    directions: np.ndarray,
    voxel_size: float,
    bmin: np.ndarray,
    bmax: np.ndarray,
    max_len: float,
    hits: Dict[Tuple[int, int, int], int],
) -> None:
    """Batch ray marching using NumPy.

    This is a big speedup vs per-ray Python loops.
    We still produce a sparse dict, but we only update it per-unique voxel.
    """

    dirs = np.asarray(directions, dtype=np.float64)
    if dirs.size == 0:
        return
    vs = float(voxel_size)
    origin = np.asarray(origin, dtype=np.float64).reshape(3)

    # Normalize directions
    n = np.linalg.norm(dirs, axis=1)
    good = n > 1e-9
    if not np.any(good):
        return
    dirs = dirs[good] / n[good][:, None]

    step_m = vs * float(RAY_STEP_VOXELS)
    steps = int(max(1, np.floor(float(max_len) / step_m)))
    # t values along the ray
    t = (np.arange(1, steps + 1, dtype=np.float64) * step_m).reshape(1, -1, 1)

    # positions: (N,steps,3)
    pos = origin.reshape(1, 1, 3) + dirs.reshape(-1, 1, 3) * t

    # bounds filter
    inside = np.all((pos >= bmin.reshape(1, 1, 3)) & (pos <= bmax.reshape(1, 1, 3)), axis=2)
    if not np.any(inside):
        return

    pos_in = pos[inside]
    idx = np.floor((pos_in - bmin.reshape(1, 3)) / vs).astype(np.int32)
    if idx.shape[0] == 0:
        return

    uniq, counts = np.unique(idx, axis=0, return_counts=True)
    for (ix, iy, iz), c in zip(uniq.tolist(), counts.tolist()):
        key = (int(ix), int(iy), int(iz))
        hits[key] = int(hits.get(key, 0) + int(c))


def _overlay_mask(img: np.ndarray, mask: np.ndarray, color=(0, 0, 255), alpha: float = 0.45) -> np.ndarray:
    if mask.ndim == 2:
        m = mask
    else:
        m = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    m = (m > 0).astype(np.uint8)
    out = img.copy()
    overlay = img.copy()
    overlay[m > 0] = color
    return cv2.addWeighted(overlay, float(alpha), out, float(1.0 - alpha), 0.0)


# -------------------------
# Capture
# -------------------------


def _open_camera(index: int, label: str, w: Optional[int], h: Optional[int]) -> cv2.VideoCapture:
    last_err: Optional[str] = None
    for backend in CAMERA_BACKENDS:
        cap = cv2.VideoCapture(int(index), int(backend))
        if not cap.isOpened():
            last_err = f"{label}: failed open index={index} backend={backend}"
            cap.release()
            continue
        if w is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w))
        if h is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h))
        for _ in range(5):
            cap.grab()
        return cap
    raise RuntimeError(last_err or f"Failed to open {label}")


def _read_synced_3(cap0: cv2.VideoCapture, cap1: cv2.VideoCapture, cap2: cv2.VideoCapture) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ok0 = cap0.grab()
    ok1 = cap1.grab()
    ok2 = cap2.grab()
    if not (ok0 and ok1 and ok2):
        raise RuntimeError("grab failed")
    ok0, f0 = cap0.retrieve()
    ok1, f1 = cap1.retrieve()
    ok2, f2 = cap2.retrieve()
    if not (ok0 and ok1 and ok2) or f0 is None or f1 is None or f2 is None:
        raise RuntimeError("retrieve failed")
    return f0, f1, f2


def _maybe_rotate_to_match(ref: np.ndarray, img: np.ndarray) -> np.ndarray:
    if not AUTO_ROTATE_SWAPPED:
        return img
    h0, w0 = ref.shape[:2]
    h, w = img.shape[:2]
    if h == w0 and w == h0:
        cw = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        if cw.shape[:2] == (h0, w0):
            return cw
        ccw = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if ccw.shape[:2] == (h0, w0):
            return ccw
    return img


def _resize_to_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    target_h = int(target_h)
    if h == target_h or target_h <= 0:
        return img
    s = float(target_h) / float(h)
    new_w = int(max(1, round(float(w) * s)))
    return cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA)


def _hstack_match_height(imgs: Sequence[np.ndarray]) -> np.ndarray:
    imgs = [im for im in imgs if im is not None]
    if not imgs:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    target_h = int(min(im.shape[0] for im in imgs))
    imgs_r = [_resize_to_height(im, target_h) for im in imgs]
    return np.hstack(imgs_r)


# -------------------------
# Main
# -------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam0", type=int, default=0)
    ap.add_argument("--cam1", type=int, default=1)
    ap.add_argument("--cam2", type=int, default=2)
    ap.add_argument("--calib0", type=Path, default=Path("cam0.yaml"))
    ap.add_argument("--calib1", type=Path, default=Path("cam1.yaml"))
    ap.add_argument("--calib2", type=Path, default=Path("cam2.yaml"))
    ap.add_argument("--poses", type=Path, default=Path("calibration_output") / "tri_cam_poses.json")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--proc-width", type=int, default=int(PROC_WIDTH), help="Processing width (downscaled)")
    ap.add_argument("--proc-height", type=int, default=int(PROC_HEIGHT), help="Processing height (downscaled)")
    args = ap.parse_args()

    calib0_raw = load_calibration_yaml(args.calib0)
    calib1_raw = load_calibration_yaml(args.calib1)
    calib2_raw = load_calibration_yaml(args.calib2)

    if not args.poses.exists():
        raise FileNotFoundError(args.poses)

    R0, t0, R1, t1, R2, t2 = load_tri_cam_poses(args.poses)

    cap0 = _open_camera(args.cam0, "cam0", args.width, args.height)
    cap1 = _open_camera(args.cam1, "cam1", args.width, args.height)
    cap2 = _open_camera(args.cam2, "cam2", args.width, args.height)

    proc_w = int(max(16, args.proc_width))
    proc_h = int(max(16, args.proc_height))

    # We'll scale intrinsics once we see the first frame size.
    calib0: Optional[CameraCalib] = None
    calib1: Optional[CameraCalib] = None
    calib2: Optional[CameraCalib] = None

    flick0 = FlickerCompensator(FLICKER_TARGET_MEAN, FLICKER_MEAN_ALPHA, FLICKER_SCALE_CLIP)
    flick1 = FlickerCompensator(FLICKER_TARGET_MEAN, FLICKER_MEAN_ALPHA, FLICKER_SCALE_CLIP)
    flick2 = FlickerCompensator(FLICKER_TARGET_MEAN, FLICKER_MEAN_ALPHA, FLICKER_SCALE_CLIP)

    bg0: Optional[np.ndarray] = None
    bg1: Optional[np.ndarray] = None
    bg2: Optional[np.ndarray] = None

    voxels: Dict[Tuple[int, int, int], int] = {}

    recording = True
    trace_rows: "list[dict[str, float]]" = []
    t0_trace: Optional[float] = None

    bmin = np.array(WORLD_BOUNDS_MIN, dtype=np.float64)
    bmax = np.array(WORLD_BOUNDS_MAX, dtype=np.float64)

    session_dir: Optional[Path] = None

    def ensure_session() -> Path:
        nonlocal session_dir
        if session_dir is None:
            ts = time.strftime("%Y%m%d_%H%M%S")
            session_dir = OUT_ROOT / ts
            session_dir.mkdir(parents=True, exist_ok=True)
        return session_dir

    try:
        while True:
            try:
                f0, f1, f2 = _read_synced_3(cap0, cap1, cap2)
            except Exception:
                continue

            # Best-effort orientation normalization (disabled by default).
            f1 = _maybe_rotate_to_match(f0, f1)
            f2 = _maybe_rotate_to_match(f0, f2)

            # Downscale for CPU speed.
            h0, w0 = f0.shape[:2]
            h1, w1 = f1.shape[:2]
            h2, w2 = f2.shape[:2]

            f0s = cv2.resize(f0, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            f1s = cv2.resize(f1, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            f2s = cv2.resize(f2, (proc_w, proc_h), interpolation=cv2.INTER_AREA)

            if calib0 is None:
                calib0 = _scale_calib(calib0_raw, float(proc_w) / float(w0), float(proc_h) / float(h0))
            if calib1 is None:
                calib1 = _scale_calib(calib1_raw, float(proc_w) / float(w1), float(proc_h) / float(h1))
            if calib2 is None:
                calib2 = _scale_calib(calib2_raw, float(proc_w) / float(w2), float(proc_h) / float(h2))

            g0 = cv2.cvtColor(f0s, cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(f1s, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(f2s, cv2.COLOR_BGR2GRAY)

            if FLICKER_COMPENSATE:
                g0 = flick0.apply(g0)
                g1 = flick1.apply(g1)
                g2 = flick2.apply(g2)

            if bg0 is None:
                bg0 = g0.astype(np.float32)
            if bg1 is None:
                bg1 = g1.astype(np.float32)
            if bg2 is None:
                bg2 = g2.astype(np.float32)

            # Diff vs background
            d0 = _absdiff_illum_comp(g0, bg0.astype(np.uint8), ILLUM_SHIFT_MODE)
            d1 = _absdiff_illum_comp(g1, bg1.astype(np.uint8), ILLUM_SHIFT_MODE)
            d2 = _absdiff_illum_comp(g2, bg2.astype(np.uint8), ILLUM_SHIFT_MODE)

            thr0 = _auto_threshold(d0)
            thr1 = _auto_threshold(d1)
            thr2 = _auto_threshold(d2)

            m0 = (d0 >= thr0).astype(np.uint8) * 255
            m1 = (d1 >= thr1).astype(np.uint8) * 255
            m2 = (d2 >= thr2).astype(np.uint8) * 255

            m0 = _morph(m0)
            m1 = _morph(m1)
            m2 = _morph(m2)

            # Update background where no motion
            if USE_RUNNING_BACKGROUND:
                a = float(BG_ALPHA)
                bg0[m0 == 0] = (1.0 - a) * bg0[m0 == 0] + a * g0[m0 == 0]
                bg1[m1 == 0] = (1.0 - a) * bg1[m1 == 0] + a * g1[m1 == 0] + 0.0
                bg2[m2 == 0] = (1.0 - a) * bg2[m2 == 0] + a * g2[m2 == 0]

            # Cast rays for each cam (limited)
            cams = [
                (g0, m0, calib0, R0, t0),
                (g1, m1, calib1, R1, t1),
                (g2, m2, calib2, R2, t2),
            ]

            # 3D point estimate from motion centroids (fast, like the old tracer overlay)
            origins = []
            dirs_w = []
            uvs = []

            for cam_idx, (_g, mask, calib, R_wc, t_wc) in enumerate(cams):
                if calib is None:
                    continue
                if not _largest_cc_ok(mask):
                    continue
                c = _mask_centroid(mask)
                if c is None:
                    continue
                u, v = c
                ray_cam = _pixel_to_ray_cam(float(u), float(v), calib)
                ray_w = _ray_to_world(ray_cam, R_wc)
                origins.append(t_wc.reshape(3))
                dirs_w.append(ray_w.reshape(3))
                uvs.append((cam_idx, float(u), float(v)))

            Xw: Optional[np.ndarray] = None
            rms_m: Optional[float] = None
            if len(origins) >= 2:
                tri = _triangulate_rays(np.stack(origins, axis=0), np.stack(dirs_w, axis=0))
                if tri is not None:
                    Xw, rms_m = tri

            for cam_idx, (_g, mask, calib, R_wc, t_wc) in enumerate(cams):
                if not _largest_cc_ok(mask):
                    continue

                if calib is None:
                    continue

                ys, xs = np.nonzero(mask)
                if ys.size == 0:
                    continue

                # Subsample
                if RAY_SAMPLE_STRIDE > 1:
                    ys = ys[:: int(RAY_SAMPLE_STRIDE)]
                    xs = xs[:: int(RAY_SAMPLE_STRIDE)]

                n_cap = int(MAX_RAYS_PER_CAM_PER_FRAME)
                # Auto-cap for tiny processing resolutions
                n_cap = int(min(n_cap, max(50, (proc_w * proc_h) // 4)))
                n = int(min(int(xs.size), int(n_cap)))
                if n <= 0:
                    continue

                # Random sample to spread across the mask
                if xs.size > n:
                    sel = np.random.choice(xs.size, size=n, replace=False)
                    xs_s = xs[sel]
                    ys_s = ys[sel]
                else:
                    xs_s = xs
                    ys_s = ys

                origin_w = (t_wc.reshape(3)).copy()  # camera center in world

                # Vectorized rays
                rays_cam = _pixels_to_rays_cam(xs_s, ys_s, calib)
                rays_w = (R_wc @ rays_cam.T).T  # (N,3)
                _dda_cast_batch(origin_w, rays_w, float(VOXEL_SIZE_M), bmin, bmax, float(MAX_RAY_LENGTH_M), voxels)

            # Record trace sample
            if Xw is not None and recording:
                ts = time.time()
                if t0_trace is None:
                    t0_trace = ts
                row = {
                    "t_s": float(ts - float(t0_trace)),
                    "X_m": float(Xw[0]),
                    "Y_m": float(Xw[1]),
                    "Z_m": float(Xw[2]),
                    "rms_m": float(rms_m) if rms_m is not None else float("nan"),
                    "n_rays": float(len(origins)),
                }
                # include per-cam centroid pixels if present
                for cam_idx, u, v in uvs:
                    row[f"u{cam_idx}"] = float(u)
                    row[f"v{cam_idx}"] = float(v)
                trace_rows.append(row)
                if len(trace_rows) > int(MAX_TRACE_SAMPLES):
                    trace_rows = trace_rows[-int(MAX_TRACE_SAMPLES) :]

            # UI
            if SHOW_OVERLAY:
                v0 = cv2.cvtColor(g0, cv2.COLOR_GRAY2BGR)
                v1 = cv2.cvtColor(g1, cv2.COLOR_GRAY2BGR)
                v2 = cv2.cvtColor(g2, cv2.COLOR_GRAY2BGR)
                if SHOW_MASKS:
                    v0 = _overlay_mask(v0, m0, alpha=float(MASK_OVERLAY_ALPHA))
                    v1 = _overlay_mask(v1, m1, alpha=float(MASK_OVERLAY_ALPHA))
                    v2 = _overlay_mask(v2, m2, alpha=float(MASK_OVERLAY_ALPHA))

                # Cameras can have different resolutions; normalize for display to avoid crashes.
                top = _hstack_match_height([v0, v1, v2])
                cv2.putText(
                    top,
                    f"voxels={len(voxels)}  vs={VOXEL_SIZE_M:.3f}m  proc={proc_w}x{proc_h}  rec={'ON' if recording else 'OFF'}",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                if Xw is not None:
                    z = float(Xw[2])
                    cv2.putText(
                        top,
                        f"X={float(Xw[0]):.2f}m  Y={float(Xw[1]):.2f}m  Z={z:.2f}m  rms={float(rms_m) if rms_m is not None else 0.0:.3f}m  rays={len(origins)}",
                        (10, 56),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

                cv2.imshow(WINDOW, top)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("r"):
                bg0 = None
                bg1 = None
                bg2 = None
                voxels.clear()
                trace_rows.clear()
                t0_trace = None
                print("Reset")
            if k == ord("s"):
                sd = ensure_session()
                if SAVE_SNAPSHOTS:
                    fn = sd / f"snapshot_{int(time.time()*1000)}.png"
                    if SHOW_OVERLAY:
                        cv2.imwrite(str(fn), top)
                    else:
                        cv2.imwrite(str(fn), f0)
                    print(f"Wrote: {fn}")
            if k == ord("t"):
                recording = not recording
                print(f"Recording: {'ON' if recording else 'OFF'}")

        # Save
        sd = ensure_session()
        vox_path = sd / "voxels.json"
        stats_path = sd / "stats.json"
        trace_csv = sd / "trace.csv"
        trace_npz = sd / "trace.npz"

        vox_list = [{"i": [int(a), int(b), int(c)], "count": int(cnt)} for (a, b, c), cnt in voxels.items()]
        vox_path.write_text(json.dumps({"voxel_size_m": VOXEL_SIZE_M, "bounds_min": WORLD_BOUNDS_MIN, "bounds_max": WORLD_BOUNDS_MAX, "voxels": vox_list}, indent=2), encoding="utf-8")

        stats = {
            "poses": str(args.poses),
            "calib0": str(args.calib0),
            "calib1": str(args.calib1),
            "calib2": str(args.calib2),
            "voxel_size_m": VOXEL_SIZE_M,
            "bounds_min": WORLD_BOUNDS_MIN,
            "bounds_max": WORLD_BOUNDS_MAX,
            "max_rays_per_cam_per_frame": MAX_RAYS_PER_CAM_PER_FRAME,
            "proc_width": proc_w,
            "proc_height": proc_h,
            "trace_rows": len(trace_rows),
        }
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

        if trace_rows:
            # Stable column set
            base_cols = ["t_s", "X_m", "Y_m", "Z_m", "rms_m", "n_rays"]
            extra = []
            for i in range(3):
                extra += [f"u{i}", f"v{i}"]
            cols = base_cols + extra

            with trace_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in trace_rows:
                    w.writerow({k: r.get(k, "") for k in cols})

            arr = {k: np.array([float(r.get(k, np.nan)) if r.get(k, "") != "" else np.nan for r in trace_rows], dtype=np.float64) for k in cols}
            np.savez_compressed(str(trace_npz), **arr)

        print(f"Saved: {vox_path}")
        if trace_rows:
            print(f"Saved: {trace_csv}")
        return 0

    finally:
        cap0.release()
        cap1.release()
        cap2.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
