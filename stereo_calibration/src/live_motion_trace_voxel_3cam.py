"""live_motion_trace_voxel_3cam.py

A 3-camera version in the spirit of live_motion_trace_voxel.py.

Key differences vs the 2-cam stereo script:
- Uses your precomputed fixed camera poses from calibration_output/tri_cam_poses.json
  (cam1_in_cam0, cam2_in_cam0) to triangulate in cam0/world frame.
- No full stereo rectification; instead uses ray-based multi-view triangulation from
  blob centroids (fast + robust).

Pipeline:
- Open 3 cameras (best-effort sync via grab/retrieve).
- Build motion masks per camera (background EMA + flicker/banding compensation).
- Pick up to N blobs in cam0.
- Match each cam0 blob to the best cam1/cam2 blobs by minimizing triangulation error.
- Triangulate XYZ (meters) in cam0 frame. Report depth Z.
- Record trace + sparse voxels. Save session.

Controls:
- q : quit (saves)
- r : reset background + clear trace/voxels
- t : toggle recording
- s : snapshot

Outputs:
calibration_output/motion_trace_3cam/<timestamp>/
- trace.csv
- trace.npz
- voxels.npz
- snapshot_*.png

Dependencies: OpenCV, NumPy, stdlib.
"""

from __future__ import annotations

import csv
import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
import argparse
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np


# =========================
# User settings (defaults)
# =========================

CAM0_INDEX = 0
CAM1_INDEX = 1
CAM2_INDEX = 2

CAMERA_BACKENDS: "tuple[int, ...]" = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)

# Capture resolution (optional). If None, use camera default.
CAPTURE_WIDTH: Optional[int] = None
CAPTURE_HEIGHT: Optional[int] = None

# If True, undistort each camera into a pinhole-like image first:
# - fisheye: uses calib.K_new (or K if K_new missing)
# - pinhole: uses standard undistort map
# This generally improves motion detection + triangulation stability.
USE_PINHOLE_REMAP = True

# Processing resolution (downscale for CPU). This is what detection/triangulation uses.
PROC_WIDTH = 320
PROC_HEIGHT = 240

# Motion detection
USE_RUNNING_BACKGROUND = True
BG_ALPHA = 0.02

# Prevent the foreground blob from being absorbed into the background.
USE_FRAME_TO_FRAME_ASSIST = True
FF_DIFF_THRESHOLD = 8

# Mask behavior
# "frame" => show/track true motion only
# "combined" => (bg OR frame) keeps seeing stationary object
MASK_MODE = "frame"  # "frame" or "combined"

BLUR_KERNEL_SIZE = 5

# Flicker / banding handling
FLICKER_COMPENSATE = True
FLICKER_METHOD = "mean"  # "mean" or "highpass"
FLICKER_TARGET_MEAN = 120.0
FLICKER_MEAN_ALPHA = 0.05
FLICKER_SCALE_CLIP = (0.6, 1.6)
HIGHPASS_SIGMA = 15.0

ILLUM_SHIFT_COMPENSATE = True
ILLUM_SHIFT_MODE = "row"  # 'global'|'row'|'col' (match 2-cam tracer default)

AUTO_THRESHOLD = True
AUTO_THRESHOLD_SIGMA = 4.0
THRESH_SCALE = 1.0
MIN_DIFF_THRESHOLD = 8
MAX_DIFF_THRESHOLD = 50
DIFF_THRESHOLD = 18

MORPH_KERNEL_SIZE = 3
MORPH_OPEN_ITERS = 0
MORPH_CLOSE_ITERS = 1

MIN_MOTION_AREA_PX = 20

# Multi-target
MAX_TRACK_BLOBS = 3
MAX_CANDIDATES_OTHER = 6

# Point plausibility
REQUIRE_Z_POSITIVE = True
MAX_TRI_RMS_M = 0.20  # reject bad matches

# Trace smoothing
DEPTH_EMA_ALPHA = 0.20

# Voxel grid
VOXEL_SIZE_M = 0.05
MAX_POINTS_IN_MEMORY = 20000

# Live plots
PLOT_HISTORY_FRAMES = 450
PLOT_HEIGHT_PX = 220
PLOT_GAP_PX = 16
PLOT_AUTO_SCALE = True
PLOT_MIN_RANGE_M = 2.0
PLOT_MARGIN_FRAC = 0.15

# UI
WINDOW_NAME = "Motion Trace 3cam (q quit, r reset, t record, s snapshot)"
SHOW_MASK_OVERLAY = True
MASK_OVERLAY_ALPHA = 0.45

DRAW_TRACK_BOX = True
TRACK_BOX_FIXED_PX: Optional[int] = 90
TRACK_BOX_SCALE = 1.2
TRACK_BOX_MIN_PX = 18
TRACK_BOX_MAX_PX = 180
FILL_TRACK_BOX = True
FILL_BOX_ALPHA = 0.18

SAVE_DEBUG_IMAGES = True
OUT_ROOT = Path("calibration_output") / "motion_trace"

# Disable rotation by default (you said laptop flip is wrong).
AUTO_ROTATE_SWAPPED = False


# =========================
# Calibration + pose loading
# =========================


@dataclass
class CameraCalib:
    model: str  # 'pinhole' or 'fisheye'
    K: np.ndarray
    D: np.ndarray
    K_new: Optional[np.ndarray] = None


@dataclass
class CameraPose:
    R: np.ndarray  # cam->world (cam0 frame)
    t: np.ndarray  # camera center in world (cam0 frame)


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


def load_poses_json(path: Path) -> Tuple[CameraPose, CameraPose, CameraPose]:
    obj = json.loads(path.read_text(encoding="utf-8"))

    def pose_from(key: str) -> CameraPose:
        d = obj[key]
        R = np.array(d["R"], dtype=np.float64).reshape(3, 3)
        t = np.array(d["t_m"], dtype=np.float64).reshape(3)
        return CameraPose(R=R, t=t)

    cam0 = CameraPose(R=np.eye(3, dtype=np.float64), t=np.zeros(3, dtype=np.float64))
    cam1 = pose_from("camera1_in_cam0")
    cam2 = pose_from("camera2_in_cam0")
    return cam0, cam1, cam2


def _scale_K(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64).copy()
    K[0, 0] *= float(sx)
    K[1, 1] *= float(sy)
    K[0, 2] *= float(sx)
    K[1, 2] *= float(sy)
    return K


def scale_calib(calib: CameraCalib, sx: float, sy: float) -> CameraCalib:
    return CameraCalib(
        model=str(calib.model),
        K=_scale_K(calib.K, sx, sy),
        D=np.asarray(calib.D, dtype=np.float64),
        K_new=None if calib.K_new is None else _scale_K(calib.K_new, sx, sy),
    )


# =========================
# Motion helpers
# =========================


def _preprocess_gray(gray: np.ndarray) -> np.ndarray:
    if BLUR_KERNEL_SIZE and int(BLUR_KERNEL_SIZE) >= 3:
        k = int(BLUR_KERNEL_SIZE)
        if k % 2 == 0:
            k += 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    return gray


class FlickerCompensator:
    def __init__(self, target_mean: float = 120.0) -> None:
        self._ema_mean: float = float(target_mean)

    def apply(self, gray_u8: np.ndarray) -> np.ndarray:
        if not FLICKER_COMPENSATE:
            return gray_u8

        if (FLICKER_METHOD or "mean").lower() == "highpass":
            blur = cv2.GaussianBlur(gray_u8, (0, 0), float(HIGHPASS_SIGMA))
            hp = cv2.subtract(gray_u8, blur)
            hp = cv2.add(hp, 128)
            return hp

        m = float(np.mean(gray_u8))
        if not np.isfinite(m) or m < 1e-6:
            return gray_u8

        a = float(FLICKER_MEAN_ALPHA)
        self._ema_mean = (1.0 - a) * float(self._ema_mean) + a * m
        scale = float(self._ema_mean) / m
        lo, hi = FLICKER_SCALE_CLIP
        scale = float(np.clip(scale, float(lo), float(hi)))
        return np.clip(gray_u8.astype(np.float32) * scale, 0, 255).astype(np.uint8)


def _absdiff_illum_comp(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = a.astype(np.int16)
    bb = b.astype(np.int16)
    d = aa - bb

    if not ILLUM_SHIFT_COMPENSATE:
        return np.abs(d).astype(np.uint8)

    mode = (ILLUM_SHIFT_MODE or "global").lower()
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


def _robust_threshold(diff_u8: np.ndarray) -> float:
    if not AUTO_THRESHOLD:
        return float(DIFF_THRESHOLD)
    v = diff_u8.astype(np.float32)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    sigma = 1.4826 * mad
    thr = (med + float(AUTO_THRESHOLD_SIGMA) * sigma) * float(THRESH_SCALE)
    return float(np.clip(thr, float(MIN_DIFF_THRESHOLD), float(MAX_DIFF_THRESHOLD)))


def _morph(mask: np.ndarray) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(MORPH_KERNEL_SIZE), int(MORPH_KERNEL_SIZE)))
    out = mask
    if int(MORPH_OPEN_ITERS) > 0:
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k, iterations=int(MORPH_OPEN_ITERS))
    if int(MORPH_CLOSE_ITERS) > 0:
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k, iterations=int(MORPH_CLOSE_ITERS))
    return out


def _update_bg(bg: np.ndarray, gray: np.ndarray, exclude_mask: np.ndarray) -> np.ndarray:
    if not USE_RUNNING_BACKGROUND:
        return bg
    a = float(BG_ALPHA)
    bg2 = bg.copy()
    inv = exclude_mask == 0
    if np.any(inv):
        bg2[inv] = (1.0 - a) * bg2[inv] + a * gray[inv]
    return bg2


def _motion_mask_from_background(bg_f32: np.ndarray, gray: np.ndarray) -> Tuple[np.ndarray, float]:
    bg_u8 = cv2.convertScaleAbs(bg_f32)
    diff = _absdiff_illum_comp(gray, bg_u8)
    thr = _robust_threshold(diff)
    _, mask = cv2.threshold(diff, int(round(thr)), 255, cv2.THRESH_BINARY)
    mask = _morph(mask)
    return mask, float(thr)


def _motion_mask_frame_to_frame(prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
    diff = _absdiff_illum_comp(gray, prev_gray)
    _, mask = cv2.threshold(diff, int(FF_DIFF_THRESHOLD), 255, cv2.THRESH_BINARY)
    mask = _morph(mask)
    return mask


def _top_blob_stats(mask: np.ndarray, max_n: int) -> "list[Tuple[Tuple[float, float], float, Tuple[int, int, int, int]]]":
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    scored = []
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < float(MIN_MOTION_AREA_PX):
            continue
        m = cv2.moments(c)
        if abs(m.get("m00", 0.0)) < 1e-9:
            continue
        cx = float(m["m10"] / m["m00"])
        cy = float(m["m01"] / m["m00"])
        x, y, w, h = cv2.boundingRect(c)
        scored.append(((cx, cy), area, (int(x), int(y), int(w), int(h))))

    scored.sort(key=lambda t: float(t[1]), reverse=True)
    return scored[: int(max(0, max_n))]


# =========================
# Geometry helpers
# =========================


@dataclass
class UndistortContext:
    mapx: np.ndarray
    mapy: np.ndarray
    K_pinhole: np.ndarray


def _build_undistort_context(calib: CameraCalib, size: Tuple[int, int]) -> UndistortContext:
    w, h = int(size[0]), int(size[1])
    if calib.model.startswith("fish"):
        Kp = calib.K_new if calib.K_new is not None else calib.K
        mapx, mapy = cv2.fisheye.initUndistortRectifyMap(
            K=calib.K,
            D=calib.D,
            R=np.eye(3, dtype=np.float64),
            P=Kp,
            size=(w, h),
            m1type=cv2.CV_16SC2,
        )
        return UndistortContext(mapx=mapx, mapy=mapy, K_pinhole=np.array(Kp, dtype=np.float64))

    # Pinhole
    mapx, mapy = cv2.initUndistortRectifyMap(
        cameraMatrix=calib.K,
        distCoeffs=calib.D,
        R=None,
        newCameraMatrix=calib.K,
        size=(w, h),
        m1type=cv2.CV_16SC2,
    )
    return UndistortContext(mapx=mapx, mapy=mapy, K_pinhole=np.array(calib.K, dtype=np.float64))


def _remap_to_pinhole(frame_bgr: np.ndarray, ctx: UndistortContext) -> np.ndarray:
    return cv2.remap(frame_bgr, ctx.mapx, ctx.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def pixel_to_ray_pinhole(u: float, v: float, K: np.ndarray) -> np.ndarray:
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x = (float(u) - cx) / fx
    y = (float(v) - cy) / fy
    d = np.array([x, y, 1.0], dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return d / n


def pixel_to_ray_cam(u: float, v: float, calib: CameraCalib) -> np.ndarray:
    if calib.model.startswith("fish"):
        Kp = calib.K_new if calib.K_new is not None else calib.K
        pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
        und = cv2.fisheye.undistortPoints(pts, calib.K, calib.D, R=np.eye(3), P=Kp).reshape(2)
        uu, vv = float(und[0]), float(und[1])
        fx, fy = float(Kp[0, 0]), float(Kp[1, 1])
        cx, cy = float(Kp[0, 2]), float(Kp[1, 2])

        x = (uu - cx) / fx
        y = (vv - cy) / fy
        d = np.array([x, y, 1.0], dtype=np.float64)
    else:
        # Pinhole: undistort to normalized coords
        pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
        und = cv2.undistortPoints(pts, calib.K, calib.D).reshape(2)
        x, y = float(und[0]), float(und[1])
        d = np.array([x, y, 1.0], dtype=np.float64)
    n = float(np.linalg.norm(d))
    if n < 1e-12:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return d / n


def _range_from_pts(pts: "deque[Tuple[float, float]]") -> Tuple[float, float, float, float]:
    ys = np.array([float(a) for (a, _b) in pts if np.isfinite(a)], dtype=np.float64)
    zs = np.array([float(b) for (_a, b) in pts if np.isfinite(b)], dtype=np.float64)
    if ys.size < 2 or zs.size < 2:
        return -1.0, 1.0, 0.0, 2.0
    y_lo = float(np.quantile(ys, 0.05))
    y_hi = float(np.quantile(ys, 0.95))
    z_lo = float(np.quantile(zs, 0.05))
    z_hi = float(np.quantile(zs, 0.95))
    if not np.isfinite(y_lo) or not np.isfinite(y_hi) or abs(y_hi - y_lo) < 1e-9:
        y_lo = float(np.nanmin(ys))
        y_hi = float(np.nanmax(ys))
    if not np.isfinite(z_lo) or not np.isfinite(z_hi) or abs(z_hi - z_lo) < 1e-9:
        z_lo = float(np.nanmin(zs))
        z_hi = float(np.nanmax(zs))
    return y_lo, y_hi, z_lo, z_hi


def _square_autorange(y_lo: float, y_hi: float, z_lo: float, z_hi: float) -> Tuple[float, float, float, float]:
    dy = float(y_hi - y_lo)
    dz = float(z_hi - z_lo)
    rng = float(max(dy, dz, float(PLOT_MIN_RANGE_M)))
    rng *= float(1.0 + 2.0 * float(PLOT_MARGIN_FRAC))
    y_c = 0.5 * float(y_lo + y_hi)
    z_c = 0.5 * float(z_lo + z_hi)
    return (y_c - 0.5 * rng, y_c + 0.5 * rng, z_c - 0.5 * rng, z_c + 0.5 * rng)


def _draw_yz_trail(plot_w: int, pts: "deque[Tuple[float, float]]") -> np.ndarray:
    plot_h = int(PLOT_HEIGHT_PX)
    plot_w = int(plot_w)
    plot = np.zeros((plot_h, plot_w, 3), dtype=np.uint8)
    plot[:] = (15, 15, 15)
    if plot_w <= 2 or plot_h <= 2:
        return plot

    if PLOT_AUTO_SCALE and pts:
        y_lo, y_hi, z_lo, z_hi = _range_from_pts(pts)
        y_min, y_max, z_min, z_max = _square_autorange(y_lo, y_hi, z_lo, z_hi)
    else:
        y_min, y_max, z_min, z_max = -1.0, 1.0, 0.0, float(PLOT_MIN_RANGE_M)

    h = plot.shape[0]
    pad_left = 20
    pad_top = 40
    pad_bottom = 30
    pad_right = 20
    avail_w = max(1, plot_w - pad_left - pad_right)
    avail_h = max(1, h - pad_top - pad_bottom)
    side = int(max(1, min(avail_w, avail_h)))
    x0 = pad_left
    y0 = pad_top
    x1 = x0 + side
    y1 = y0 + side

    cv2.rectangle(plot, (0, 0), (plot_w - 1, h - 1), (80, 80, 80), 1)
    cv2.rectangle(plot, (x0, y0), (x1, y1), (110, 110, 110), 2)
    cv2.putText(plot, "YZ trail (Z horiz, Y vert)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)

    def _u_from_z(z: float) -> int:
        return int(round(x0 + (z - z_min) / (z_max - z_min) * side))

    def _v_from_y(y: float) -> int:
        return int(round(y1 - (y - y_min) / (y_max - y_min) * side))

    u0 = _u_from_z(0.0)
    v0 = _v_from_y(0.0)
    cv2.line(plot, (u0, y0), (u0, y1), (40, 40, 40), 1)
    cv2.line(plot, (x0, v0), (x1, v0), (40, 40, 40), 1)

    if not pts:
        cv2.putText(plot, "(no data)", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        return plot

    px = []
    for (y, z) in pts:
        if not np.isfinite(y) or not np.isfinite(z):
            continue
        u = int(np.clip(_u_from_z(float(z)), x0, x1))
        v = int(np.clip(_v_from_y(float(y)), y0, y1))
        px.append((u, v))

    if len(px) >= 2:
        cv2.polylines(plot, [np.array(px, dtype=np.int32)], False, (0, 255, 0), 2)
        cv2.circle(plot, px[-1], 5, (0, 255, 255), -1)

    cv2.putText(plot, f"Z[{z_min:.1f},{z_max:.1f}]m  Y[{y_min:.1f},{y_max:.1f}]m", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2, cv2.LINE_AA)
    return plot


def _draw_xz_trail_fixed(plot_w: int, pts: "deque[Tuple[float, float]]") -> np.ndarray:
    plot_h = int(PLOT_HEIGHT_PX)
    plot_w = int(plot_w)
    plot = np.zeros((plot_h, plot_w, 3), dtype=np.uint8)
    plot[:] = (15, 15, 15)
    if plot_w <= 2 or plot_h <= 2:
        return plot

    if PLOT_AUTO_SCALE and pts:
        xs = np.array([float(a) for (a, _b) in pts if np.isfinite(a)], dtype=np.float64)
        zs = np.array([float(b) for (_a, b) in pts if np.isfinite(b)], dtype=np.float64)
        if xs.size >= 2 and zs.size >= 2:
            x_lo = float(np.quantile(xs, 0.05))
            x_hi = float(np.quantile(xs, 0.95))
            z_lo = float(np.quantile(zs, 0.05))
            z_hi = float(np.quantile(zs, 0.95))
            if abs(x_hi - x_lo) < 1e-9:
                x_lo = float(np.nanmin(xs))
                x_hi = float(np.nanmax(xs))
            if abs(z_hi - z_lo) < 1e-9:
                z_lo = float(np.nanmin(zs))
                z_hi = float(np.nanmax(zs))
            dx = float(x_hi - x_lo)
            dz = float(z_hi - z_lo)
            rng = float(max(dx, dz, float(PLOT_MIN_RANGE_M)))
            rng *= float(1.0 + 2.0 * float(PLOT_MARGIN_FRAC))
            x_c = 0.5 * float(x_lo + x_hi)
            z_c = 0.5 * float(z_lo + z_hi)
            x_min, x_max = (x_c - 0.5 * rng, x_c + 0.5 * rng)
            z_min, z_max = (z_c - 0.5 * rng, z_c + 0.5 * rng)
        else:
            x_min, x_max, z_min, z_max = -1.0, 1.0, 0.0, float(PLOT_MIN_RANGE_M)
    else:
        x_min, x_max, z_min, z_max = -1.0, 1.0, 0.0, float(PLOT_MIN_RANGE_M)

    h = plot.shape[0]
    pad_left = 20
    pad_top = 40
    pad_bottom = 30
    pad_right = 20
    avail_w = max(1, plot_w - pad_left - pad_right)
    avail_h = max(1, h - pad_top - pad_bottom)
    side = int(max(1, min(avail_w, avail_h)))
    x0 = pad_left
    y0 = pad_top
    x1 = x0 + side
    y1 = y0 + side

    cv2.rectangle(plot, (0, 0), (plot_w - 1, h - 1), (80, 80, 80), 1)
    cv2.rectangle(plot, (x0, y0), (x1, y1), (110, 110, 110), 2)
    cv2.putText(plot, "XZ trail", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)

    def _u_from_x(x: float) -> int:
        return int(round(x0 + (x - x_min) / (x_max - x_min) * side))

    def _v_from_z(z: float) -> int:
        return int(round(y1 - (z - z_min) / (z_max - z_min) * side))

    u0 = _u_from_x(0.0)
    v0 = _v_from_z(0.0)
    cv2.line(plot, (u0, y0), (u0, y1), (40, 40, 40), 1)
    cv2.line(plot, (x0, v0), (x1, v0), (40, 40, 40), 1)

    if not pts:
        cv2.putText(plot, "(no data)", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        return plot

    px = []
    for (x, z) in pts:
        if not np.isfinite(x) or not np.isfinite(z):
            continue
        u = int(np.clip(_u_from_x(float(x)), x0, x1))
        v = int(np.clip(_v_from_z(float(z)), y0, y1))
        px.append((u, v))

    if len(px) >= 2:
        cv2.polylines(plot, [np.array(px, dtype=np.int32)], False, (0, 255, 0), 2)
        cv2.circle(plot, px[-1], 5, (0, 255, 255), -1)

    cv2.putText(plot, f"X[{x_min:.1f},{x_max:.1f}]m  Z[{z_min:.1f},{z_max:.1f}]m", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2, cv2.LINE_AA)
    return plot


def _draw_z_time(plot_w: int, tz: "deque[Tuple[float, float]]") -> np.ndarray:
    plot_h = int(PLOT_HEIGHT_PX)
    plot_w = int(plot_w)
    plot = np.zeros((plot_h, plot_w, 3), dtype=np.uint8)
    plot[:] = (15, 15, 15)
    if plot_w <= 2 or plot_h <= 2:
        return plot

    cv2.rectangle(plot, (0, 0), (plot_w - 1, plot_h - 1), (80, 80, 80), 1)
    cv2.putText(plot, "Z vs time", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)

    if not tz:
        cv2.putText(plot, "(no data)", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        return plot

    t0 = float(tz[0][0])
    ts = np.array([float(t - t0) for (t, _z) in tz], dtype=np.float64)
    zs = np.array([float(z) for (_t, z) in tz], dtype=np.float64)

    if PLOT_AUTO_SCALE and zs.size >= 2:
        z_lo = float(np.quantile(zs, 0.05))
        z_hi = float(np.quantile(zs, 0.95))
        if abs(z_hi - z_lo) < 1e-9:
            z_lo = float(np.nanmin(zs))
            z_hi = float(np.nanmax(zs))
        rng = float(max(z_hi - z_lo, float(PLOT_MIN_RANGE_M)))
        rng *= float(1.0 + 2.0 * float(PLOT_MARGIN_FRAC))
        z_c = 0.5 * float(z_lo + z_hi)
        z_min = float(z_c - 0.5 * rng)
        z_max = float(z_c + 0.5 * rng)
    else:
        z_min = 0.0
        z_max = float(PLOT_MIN_RANGE_M)

    t_min = float(max(0.0, float(ts.max()) - 10.0))
    t_max = float(ts.max())
    if t_max - t_min < 1e-6:
        t_max = t_min + 1.0

    x0, y0, x1, y1 = 30, 40, plot_w - 20, plot_h - 30
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)

    pts = []
    for t, z in zip(ts, zs):
        if float(t) < t_min:
            continue
        tn = (float(t) - t_min) / (t_max - t_min)
        zn = (float(z) - z_min) / (z_max - z_min)
        tn = float(np.clip(tn, 0.0, 1.0))
        zn = float(np.clip(zn, 0.0, 1.0))
        u = int(round(x0 + tn * (w - 1)))
        v = int(round(y1 - zn * (h - 1)))
        pts.append((u, v))

    if len(pts) >= 2:
        cv2.polylines(plot, [np.array(pts, dtype=np.int32)], False, (0, 255, 0), 2)
        cv2.circle(plot, pts[-1], 4, (0, 255, 255), -1)

    cv2.putText(plot, f"t[{t_min:.1f},{t_max:.1f}]s  Z[{z_min:.1f},{z_max:.1f}]m", (10, plot_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2, cv2.LINE_AA)
    return plot


def _compose_plots(total_w: int, yz_pts, xz_pts, tz_pts) -> np.ndarray:
    total_w = int(total_w)
    h = int(PLOT_HEIGHT_PX)
    strip = np.zeros((h, total_w, 3), dtype=np.uint8)
    strip[:] = (10, 10, 10)

    gap = int(PLOT_GAP_PX)
    panel_w = max(50, (total_w - 2 * gap) // 3)

    yz = _draw_yz_trail(panel_w, yz_pts)
    xz = _draw_xz_trail_fixed(panel_w, xz_pts)
    zt = _draw_z_time(total_w - 2 * panel_w - 2 * gap, tz_pts)

    x = 0
    strip[:, x : x + yz.shape[1]] = yz
    x += yz.shape[1] + gap
    strip[:, x : x + xz.shape[1]] = xz
    x += xz.shape[1] + gap
    strip[:, x : x + zt.shape[1]] = zt
    return strip


def ray_to_world(d_cam: np.ndarray, pose: CameraPose) -> np.ndarray:
    return (pose.R @ d_cam.reshape(3, 1)).reshape(3)


def triangulate_rays(origins: np.ndarray, dirs: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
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

    errs = []
    for o, d in zip(origins, dirs):
        v = X - o
        perp = v - d * float(np.dot(v, d))
        errs.append(float(np.linalg.norm(perp)))
    rms = float(np.sqrt(np.mean(np.square(errs)))) if errs else 0.0
    return X, rms


def voxel_index(p: Tuple[float, float, float], voxel_size_m: float) -> Tuple[int, int, int]:
    X, Y, Z = p
    vs = float(voxel_size_m)
    return (int(np.floor(X / vs)), int(np.floor(Y / vs)), int(np.floor(Z / vs)))


# =========================
# Drawing helpers
# =========================


def _overlay_mask(img: np.ndarray, mask: np.ndarray, color_bgr=(0, 0, 255), alpha: float = 0.45) -> np.ndarray:
    out = img.copy()
    m = (mask > 0).astype(np.uint8)
    overlay = out.copy()
    overlay[m > 0] = color_bgr
    return cv2.addWeighted(overlay, float(alpha), out, float(1.0 - alpha), 0.0)


def _square_box_from_center(u: float, v: float, side_px: int, w: int, h: int) -> Tuple[int, int, int, int]:
    s = int(side_px)
    s = int(np.clip(s, int(TRACK_BOX_MIN_PX), int(TRACK_BOX_MAX_PX)))
    x0 = int(round(float(u) - 0.5 * s))
    y0 = int(round(float(v) - 0.5 * s))
    x1 = x0 + s
    y1 = y0 + s
    x0 = int(np.clip(x0, 0, w - 1))
    y0 = int(np.clip(y0, 0, h - 1))
    x1 = int(np.clip(x1, 1, w))
    y1 = int(np.clip(y1, 1, h))
    return x0, y0, x1, y1


def _overlay_square(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, color_bgr, alpha: float) -> np.ndarray:
    out = img.copy()
    overlay = out.copy()
    overlay[y0:y1, x0:x1] = color_bgr
    return cv2.addWeighted(overlay, float(alpha), out, float(1.0 - alpha), 0.0)


# =========================
# Capture
# =========================


def _open_camera(index: int, label: str) -> cv2.VideoCapture:
    last_err: Optional[str] = None
    for backend in CAMERA_BACKENDS:
        cap = cv2.VideoCapture(int(index), int(backend))
        if not cap.isOpened():
            last_err = f"{label}: failed open index={index} backend={backend}"
            cap.release()
            continue
        if CAPTURE_WIDTH is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(CAPTURE_WIDTH))
        if CAPTURE_HEIGHT is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(CAPTURE_HEIGHT))
        for _ in range(5):
            cap.grab()
        return cap
    raise RuntimeError(last_err or f"Failed to open {label}")


def _read_synced_3(cap0: cv2.VideoCapture, cap1: cv2.VideoCapture, cap2: cv2.VideoCapture) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    ok0 = cap0.grab()
    ok1 = cap1.grab()
    ok2 = cap2.grab()
    t = time.perf_counter()
    if not (ok0 and ok1 and ok2):
        raise RuntimeError("grab failed")

    ok0, f0 = cap0.retrieve()
    ok1, f1 = cap1.retrieve()
    ok2, f2 = cap2.retrieve()
    if not (ok0 and ok1 and ok2) or f0 is None or f1 is None or f2 is None:
        raise RuntimeError("retrieve failed")

    return f0, f1, f2, t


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


# =========================
# Main
# =========================


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="3-camera motion trace triangulation (live_motion_trace_voxel spirit)")
    p.add_argument("--cam0", type=int, default=int(CAM0_INDEX))
    p.add_argument("--cam1", type=int, default=int(CAM1_INDEX))
    p.add_argument("--cam2", type=int, default=int(CAM2_INDEX))
    p.add_argument("--calib0", type=str, default="cam0.yaml")
    p.add_argument("--calib1", type=str, default="cam1.yaml")
    p.add_argument("--calib2", type=str, default="cam2.yaml")
    p.add_argument("--poses", type=str, default=str(Path("calibration_output") / "tri_cam_poses.json"))
    p.add_argument("--proc", type=int, nargs=2, metavar=("W", "H"), default=(int(PROC_WIDTH), int(PROC_HEIGHT)))
    p.add_argument("--voxel", type=float, default=float(VOXEL_SIZE_M))
    p.add_argument("--max-blobs", type=int, default=int(MAX_TRACK_BLOBS))
    p.add_argument("--max-candidates", type=int, default=int(MAX_CANDIDATES_OTHER))
    p.add_argument("--max-rms", type=float, default=float(MAX_TRI_RMS_M))
    p.add_argument("--mask-mode", type=str, default=str(MASK_MODE), choices=["frame", "combined"])
    p.add_argument("--ff", type=int, default=int(FF_DIFF_THRESHOLD), help="frame-to-frame diff threshold")
    p.add_argument("--no-ff", action="store_true", help="disable frame-to-frame assist")
    p.add_argument("--illum", type=str, default=str(ILLUM_SHIFT_MODE), choices=["global", "row", "col"], help="illum shift mode")
    p.add_argument("--no-illum", action="store_true", help="disable illumination-shift compensation")
    p.add_argument("--no-remap", action="store_true", help="disable undistort/remap-to-pinhole step")
    p.add_argument("--out-root", type=str, default=str(OUT_ROOT))
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    global PROC_WIDTH, PROC_HEIGHT, VOXEL_SIZE_M, MAX_TRACK_BLOBS, MAX_CANDIDATES_OTHER, MAX_TRI_RMS_M, OUT_ROOT, MASK_MODE
    global USE_FRAME_TO_FRAME_ASSIST, FF_DIFF_THRESHOLD, ILLUM_SHIFT_MODE, ILLUM_SHIFT_COMPENSATE, USE_PINHOLE_REMAP
    PROC_WIDTH, PROC_HEIGHT = int(args.proc[0]), int(args.proc[1])
    VOXEL_SIZE_M = float(args.voxel)
    MAX_TRACK_BLOBS = int(args.max_blobs)
    MAX_CANDIDATES_OTHER = int(args.max_candidates)
    MAX_TRI_RMS_M = float(args.max_rms)
    MASK_MODE = str(args.mask_mode)
    FF_DIFF_THRESHOLD = int(args.ff)
    USE_FRAME_TO_FRAME_ASSIST = not bool(args.no_ff)
    ILLUM_SHIFT_MODE = str(args.illum)
    ILLUM_SHIFT_COMPENSATE = not bool(args.no_illum)
    USE_PINHOLE_REMAP = not bool(args.no_remap)
    OUT_ROOT = Path(args.out_root)

    calib0_raw = load_calibration_yaml(Path(args.calib0))
    calib1_raw = load_calibration_yaml(Path(args.calib1))
    calib2_raw = load_calibration_yaml(Path(args.calib2))

    poses_path = Path(args.poses)
    if not poses_path.exists():
        raise FileNotFoundError(poses_path)
    pose0, pose1, pose2 = load_poses_json(poses_path)

    cap0 = _open_camera(int(args.cam0), "cam0")
    cap1 = _open_camera(int(args.cam1), "cam1")
    cap2 = _open_camera(int(args.cam2), "cam2")

    flick0 = FlickerCompensator(target_mean=float(FLICKER_TARGET_MEAN))
    flick1 = FlickerCompensator(target_mean=float(FLICKER_TARGET_MEAN))
    flick2 = FlickerCompensator(target_mean=float(FLICKER_TARGET_MEAN))

    bg0: Optional[np.ndarray] = None
    bg1: Optional[np.ndarray] = None
    bg2: Optional[np.ndarray] = None

    prev0: Optional[np.ndarray] = None
    prev1: Optional[np.ndarray] = None
    prev2: Optional[np.ndarray] = None

    # Calib after scaling to proc size
    calib0: Optional[CameraCalib] = None
    calib1: Optional[CameraCalib] = None
    calib2: Optional[CameraCalib] = None

    und0: Optional[UndistortContext] = None
    und1: Optional[UndistortContext] = None
    und2: Optional[UndistortContext] = None

    recording = True

    samples = []
    voxels: Dict[Tuple[int, int, int], int] = {}

    yz_trail: deque[Tuple[float, float]] = deque(maxlen=int(PLOT_HISTORY_FRAMES))
    xz_trail: deque[Tuple[float, float]] = deque(maxlen=int(PLOT_HISTORY_FRAMES))
    zt_hist: deque[Tuple[float, float]] = deque(maxlen=int(PLOT_HISTORY_FRAMES))

    depth_ema: Optional[float] = None

    session_dir: Optional[Path] = None

    def ensure_session() -> Path:
        nonlocal session_dir
        if session_dir is None:
            ts = time.strftime("%Y%m%d_%H%M%S")
            session_dir = OUT_ROOT / ts
            session_dir.mkdir(parents=True, exist_ok=True)
        return session_dir

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        while True:
            try:
                f0, f1, f2, t = _read_synced_3(cap0, cap1, cap2)
            except Exception:
                continue

            f1 = _maybe_rotate_to_match(f0, f1)
            f2 = _maybe_rotate_to_match(f0, f2)

            h0, w0 = f0.shape[:2]
            h1, w1 = f1.shape[:2]
            h2, w2 = f2.shape[:2]

            f0s = cv2.resize(f0, (int(PROC_WIDTH), int(PROC_HEIGHT)), interpolation=cv2.INTER_AREA)
            f1s = cv2.resize(f1, (int(PROC_WIDTH), int(PROC_HEIGHT)), interpolation=cv2.INTER_AREA)
            f2s = cv2.resize(f2, (int(PROC_WIDTH), int(PROC_HEIGHT)), interpolation=cv2.INTER_AREA)

            if calib0 is None:
                calib0 = scale_calib(calib0_raw, float(PROC_WIDTH) / float(w0), float(PROC_HEIGHT) / float(h0))
            if calib1 is None:
                calib1 = scale_calib(calib1_raw, float(PROC_WIDTH) / float(w1), float(PROC_HEIGHT) / float(h1))
            if calib2 is None:
                calib2 = scale_calib(calib2_raw, float(PROC_WIDTH) / float(w2), float(PROC_HEIGHT) / float(h2))

            # Undistort/remap each camera into a pinhole-like image at PROC resolution.
            if USE_PINHOLE_REMAP:
                if und0 is None:
                    und0 = _build_undistort_context(calib0, (int(PROC_WIDTH), int(PROC_HEIGHT)))
                if und1 is None:
                    und1 = _build_undistort_context(calib1, (int(PROC_WIDTH), int(PROC_HEIGHT)))
                if und2 is None:
                    und2 = _build_undistort_context(calib2, (int(PROC_WIDTH), int(PROC_HEIGHT)))

                f0s = _remap_to_pinhole(f0s, und0)
                f1s = _remap_to_pinhole(f1s, und1)
                f2s = _remap_to_pinhole(f2s, und2)

            g0 = _preprocess_gray(cv2.cvtColor(f0s, cv2.COLOR_BGR2GRAY))
            g1 = _preprocess_gray(cv2.cvtColor(f1s, cv2.COLOR_BGR2GRAY))
            g2 = _preprocess_gray(cv2.cvtColor(f2s, cv2.COLOR_BGR2GRAY))

            g0 = flick0.apply(g0)
            g1 = flick1.apply(g1)
            g2 = flick2.apply(g2)

            if bg0 is None:
                bg0 = g0.astype(np.float32)
            if bg1 is None:
                bg1 = g1.astype(np.float32)
            if bg2 is None:
                bg2 = g2.astype(np.float32)

            m0_bg, thr0 = _motion_mask_from_background(bg0, g0)
            m1_bg, thr1 = _motion_mask_from_background(bg1, g1)
            m2_bg, thr2 = _motion_mask_from_background(bg2, g2)

            if USE_FRAME_TO_FRAME_ASSIST and prev0 is not None and prev1 is not None and prev2 is not None:
                m0_ff = _motion_mask_frame_to_frame(prev0, g0)
                m1_ff = _motion_mask_frame_to_frame(prev1, g1)
                m2_ff = _motion_mask_frame_to_frame(prev2, g2)
                if str(MASK_MODE).lower() == "combined":
                    m0 = cv2.bitwise_or(m0_bg, m0_ff)
                    m1 = cv2.bitwise_or(m1_bg, m1_ff)
                    m2 = cv2.bitwise_or(m2_bg, m2_ff)
                else:
                    m0, m1, m2 = m0_ff, m1_ff, m2_ff
            else:
                m0, m1, m2 = m0_bg, m1_bg, m2_bg

            bg0 = _update_bg(bg0, g0, m0)
            bg1 = _update_bg(bg1, g1, m1)
            bg2 = _update_bg(bg2, g2, m2)

            blobs0 = _top_blob_stats(m0, int(MAX_TRACK_BLOBS))
            blobs1 = _top_blob_stats(m1, int(MAX_CANDIDATES_OTHER))
            blobs2 = _top_blob_stats(m2, int(MAX_CANDIDATES_OTHER))

            used1: set[int] = set()
            used2: set[int] = set()

            colors = [(0, 255, 255), (255, 180, 0), (255, 0, 180)]

            # Prepare visuals
            v0 = f0s.copy()
            v1 = f1s.copy()
            v2 = f2s.copy()
            if SHOW_MASK_OVERLAY:
                v0 = _overlay_mask(v0, m0, alpha=float(MASK_OVERLAY_ALPHA))
                v1 = _overlay_mask(v1, m1, alpha=float(MASK_OVERLAY_ALPHA))
                v2 = _overlay_mask(v2, m2, alpha=float(MASK_OVERLAY_ALPHA))

            best_xyz: Optional[Tuple[float, float, float]] = None
            best_rms: Optional[float] = None

            # Track each cam0 blob by selecting the best match combination
            for track_id, b0 in enumerate(blobs0):
                (u0, v0c), _a0, (_x0, _y0, bw0, bh0) = b0
                col = colors[int(track_id) % len(colors)]

                if TRACK_BOX_FIXED_PX is not None:
                    side = int(TRACK_BOX_FIXED_PX)
                else:
                    side = int(round(float(max(bw0, bh0)) * float(TRACK_BOX_SCALE)))

                # candidates include "None" for missing cam
                cand1 = [None] + [i for i in range(len(blobs1)) if i not in used1]
                cand2 = [None] + [i for i in range(len(blobs2)) if i not in used2]

                # cam0 ray
                assert calib0 is not None and calib1 is not None and calib2 is not None
                if USE_PINHOLE_REMAP:
                    assert und0 is not None and und1 is not None and und2 is not None
                    d0 = ray_to_world(pixel_to_ray_pinhole(u0, v0c, und0.K_pinhole), pose0)
                else:
                    d0 = ray_to_world(pixel_to_ray_cam(u0, v0c, calib0), pose0)

                best = None
                best_score = float("inf")
                best_used = (None, None)

                for i1 in cand1:
                    for i2 in cand2:
                        origins = [pose0.t]
                        dirs = [d0]
                        if i1 is not None:
                            (u1, v1c), _a1, _bb1 = blobs1[int(i1)]
                            if USE_PINHOLE_REMAP:
                                d1 = ray_to_world(pixel_to_ray_pinhole(u1, v1c, und1.K_pinhole), pose1)
                            else:
                                d1 = ray_to_world(pixel_to_ray_cam(u1, v1c, calib1), pose1)
                            origins.append(pose1.t)
                            dirs.append(d1)
                        if i2 is not None:
                            (u2, v2c), _a2, _bb2 = blobs2[int(i2)]
                            if USE_PINHOLE_REMAP:
                                d2 = ray_to_world(pixel_to_ray_pinhole(u2, v2c, und2.K_pinhole), pose2)
                            else:
                                d2 = ray_to_world(pixel_to_ray_cam(u2, v2c, calib2), pose2)
                            origins.append(pose2.t)
                            dirs.append(d2)

                        if len(origins) < 2:
                            continue

                        tri = triangulate_rays(np.stack(origins, axis=0), np.stack(dirs, axis=0))
                        if tri is None:
                            continue
                        X, rms = tri

                        if REQUIRE_Z_POSITIVE and float(X[2]) <= 0.05:
                            continue

                        # Prefer 3 rays slightly, otherwise minimize rms.
                        score = float(rms) - (0.02 if len(origins) == 3 else 0.0)
                        if score < best_score:
                            best_score = score
                            best = (X, float(rms), i1, i2)

                if best is None:
                    continue

                X, rms, i1_best, i2_best = best
                if float(rms) > float(MAX_TRI_RMS_M):
                    continue

                # Mark used blobs in other cameras
                if i1_best is not None:
                    used1.add(int(i1_best))
                if i2_best is not None:
                    used2.add(int(i2_best))

                # Draw boxes
                if DRAW_TRACK_BOX:
                    x0, y0, x1, y1 = _square_box_from_center(u0, v0c, side, int(PROC_WIDTH), int(PROC_HEIGHT))
                    if FILL_TRACK_BOX:
                        v0 = _overlay_square(v0, x0, y0, x1, y1, col, float(FILL_BOX_ALPHA))
                    cv2.rectangle(v0, (x0, y0), (x1, y1), col, 2)
                    cv2.putText(v0, f"{track_id}", (x0 + 4, max(18, y0 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)

                if i1_best is not None and DRAW_TRACK_BOX:
                    (u1, v1c), _a1, (_x, _y, bw, bh) = blobs1[int(i1_best)]
                    side1 = int(TRACK_BOX_FIXED_PX) if TRACK_BOX_FIXED_PX is not None else int(round(float(max(bw, bh)) * float(TRACK_BOX_SCALE)))
                    x0, y0, x1, y1 = _square_box_from_center(u1, v1c, side1, int(PROC_WIDTH), int(PROC_HEIGHT))
                    if FILL_TRACK_BOX:
                        v1 = _overlay_square(v1, x0, y0, x1, y1, col, float(FILL_BOX_ALPHA))
                    cv2.rectangle(v1, (x0, y0), (x1, y1), col, 2)

                if i2_best is not None and DRAW_TRACK_BOX:
                    (u2, v2c), _a2, (_x, _y, bw, bh) = blobs2[int(i2_best)]
                    side2 = int(TRACK_BOX_FIXED_PX) if TRACK_BOX_FIXED_PX is not None else int(round(float(max(bw, bh)) * float(TRACK_BOX_SCALE)))
                    x0, y0, x1, y1 = _square_box_from_center(u2, v2c, side2, int(PROC_WIDTH), int(PROC_HEIGHT))
                    if FILL_TRACK_BOX:
                        v2 = _overlay_square(v2, x0, y0, x1, y1, col, float(FILL_BOX_ALPHA))
                    cv2.rectangle(v2, (x0, y0), (x1, y1), col, 2)

                # Record
                if recording:
                    ts = float(t)
                    samples.append(
                        {
                            "t_s": ts,
                            "track_id": int(track_id),
                            "X_m": float(X[0]),
                            "Y_m": float(X[1]),
                            "Z_m": float(X[2]),
                            "rms_m": float(rms),
                            "u0": float(u0),
                            "v0": float(v0c),
                            "u1": float(blobs1[int(i1_best)][0][0]) if i1_best is not None else float("nan"),
                            "v1": float(blobs1[int(i1_best)][0][1]) if i1_best is not None else float("nan"),
                            "u2": float(blobs2[int(i2_best)][0][0]) if i2_best is not None else float("nan"),
                            "v2": float(blobs2[int(i2_best)][0][1]) if i2_best is not None else float("nan"),
                        }
                    )
                    if len(samples) > int(MAX_POINTS_IN_MEMORY):
                        samples = samples[-int(MAX_POINTS_IN_MEMORY) :]

                    yz_trail.append((float(X[1]), float(X[2])))
                    xz_trail.append((float(X[0]), float(X[2])))
                    zt_hist.append((float(ts), float(X[2])))

                    vox = voxel_index((float(X[0]), float(X[1]), float(X[2])), float(VOXEL_SIZE_M))
                    voxels[vox] = int(voxels.get(vox, 0) + 1)

                # Keep the best for display
                best_xyz = (float(X[0]), float(X[1]), float(X[2]))
                best_rms = float(rms)

            # Compose UI
            top = np.hstack([v0, v1, v2])
            m0c = cv2.cvtColor(m0, cv2.COLOR_GRAY2BGR)
            m1c = cv2.cvtColor(m1, cv2.COLOR_GRAY2BGR)
            m2c = cv2.cvtColor(m2, cv2.COLOR_GRAY2BGR)
            masks_row = np.hstack([m0c, m1c, m2c])

            overlay = np.vstack([top, masks_row])
            plots = _compose_plots(overlay.shape[1], yz_trail, xz_trail, zt_hist)
            overlay = np.vstack([overlay, plots])

            status = "REC" if recording else "PAUSE"
            nz0 = int(cv2.countNonZero(m0))
            nz1 = int(cv2.countNonZero(m1))
            nz2 = int(cv2.countNonZero(m2))
            cv2.putText(
                overlay,
                (
                    f"{status} | thr0={thr0:.1f} thr1={thr1:.1f} thr2={thr2:.1f}  "
                    f"nz0={nz0} nz1={nz1} nz2={nz2}  vox={len(voxels)} pts={len(samples)}  "
                    f"voxel={VOXEL_SIZE_M:.3f}m  mask={MASK_MODE} ff={'on' if USE_FRAME_TO_FRAME_ASSIST else 'off'}({FF_DIFF_THRESHOLD}) remap={'on' if USE_PINHOLE_REMAP else 'off'}"
                ),
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if best_xyz is not None:
                X, Y, Z = best_xyz
                if depth_ema is None:
                    depth_ema = float(Z)
                else:
                    a = float(DEPTH_EMA_ALPHA)
                    depth_ema = (1.0 - a) * float(depth_ema) + a * float(Z)
                cv2.putText(
                    overlay,
                    f"XYZ(cam0)[m]: X={X:+.3f} Y={Y:+.3f} Z={Z:+.3f}  rms={best_rms if best_rms is not None else 0.0:.3f}  Z_ema={depth_ema:.3f}",
                    (10, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    overlay,
                    "No matched motion blob (move a distinct object in view)",
                    (10, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.putText(
                overlay,
                "q=quit/save  r=reset  t=toggle record  s=snapshot",
                (10, overlay.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(WINDOW_NAME, overlay)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("r"):
                bg0 = None
                bg1 = None
                bg2 = None
                prev0 = None
                prev1 = None
                prev2 = None
                voxels.clear()
                samples.clear()
                yz_trail.clear()
                xz_trail.clear()
                zt_hist.clear()
                depth_ema = None
                print("Reset")
            if k == ord("t"):
                recording = not recording
                print(f"Recording: {'ON' if recording else 'OFF'}")
            if k == ord("s"):
                sd = ensure_session()
                if SAVE_DEBUG_IMAGES:
                    base = sd / f"snapshot_{int(time.time()*1000)}"
                    cv2.imwrite(str(base.with_suffix("_overlay.png")), overlay)
                    cv2.imwrite(str(base.with_suffix("_top.png")), top)
                    cv2.imwrite(str(base.with_suffix("_masks.png")), masks_row)
                    print(f"Wrote: {base}")

            prev0, prev1, prev2 = g0, g1, g2

        # Save session
        sd = ensure_session()
        trace_csv = sd / "trace.csv"
        trace_npz = sd / "trace.npz"
        vox_npz = sd / "voxels.npz"

        if samples:
            t0s = float(samples[0]["t_s"])
            for r in samples:
                r["t_s"] = float(r["t_s"]) - t0s

            cols = ["t_s", "track_id", "X_m", "Y_m", "Z_m", "rms_m", "u0", "v0", "u1", "v1", "u2", "v2"]
            with trace_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in samples:
                    w.writerow({k: r.get(k, "") for k in cols})

            arr = {k: np.array([float(r.get(k, np.nan)) for r in samples], dtype=np.float64) for k in cols}
            xyz = np.stack([arr["X_m"], arr["Y_m"], arr["Z_m"]], axis=1) if len(samples) else np.zeros((0, 3), dtype=np.float64)
            uv0 = np.stack([arr["u0"], arr["v0"]], axis=1) if len(samples) else np.zeros((0, 2), dtype=np.float64)
            uv1 = np.stack([arr["u1"], arr["v1"]], axis=1) if len(samples) else np.zeros((0, 2), dtype=np.float64)
            uv2 = np.stack([arr["u2"], arr["v2"]], axis=1) if len(samples) else np.zeros((0, 2), dtype=np.float64)
            np.savez_compressed(str(trace_npz), **arr, xyz_m=xyz, uv0=uv0, uv1=uv1, uv2=uv2)

        if voxels:
            keys = np.array(list(voxels.keys()), dtype=np.int32)
            counts = np.array([int(voxels[k]) for k in voxels.keys()], dtype=np.int32)
            np.savez_compressed(str(vox_npz), ijk=keys, counts=counts, voxel_size_m=float(VOXEL_SIZE_M))

        print(f"Saved: {sd}")
        return 0

    finally:
        cap0.release()
        cap1.release()
        cap2.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
