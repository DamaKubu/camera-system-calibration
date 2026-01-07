"""live_motion_trace_voxel.py

Record a 3D movement trace from two fisheye cameras using a simple
"voxel mindset" pipeline:

- Read synchronized stereo frames (best-effort) using grab()/retrieve()
- Fisheye stereo rectification -> pinhole rectified pair
- Motion mask via abs brightness difference vs running background
- Find dominant moving blob centroid in left, match centroid in right
  within a small epipolar row band
- Triangulate a single 3D point per frame (left rectified camera frame)
- Accumulate points into a sparse voxel grid and save a trace to disk

This is intended for indoor / not insanely fast motion.

Controls
- q : quit (saves session)
- r : reset background + clear trail
- t : toggle recording on/off
- s : save snapshot (images + current trace)

Outputs (created under calibration_output/motion_trace/<timestamp>/)
- trace.csv              : timestamp, X, Y, Z (meters), disparity, uL,vL,uR,vR
- trace.npz              : same data as arrays
- voxels.npz             : sparse voxel indices + counts
- snapshot_*.png         : debug images (optional)

Dependencies
- Python 3.9+
- OpenCV
- NumPy

NOTE
- This tracks the dominant moving blob. If you want *your* body motion,
  you typically need a specific marker (LED/bright object) or a proper
  person tracker; this script stays intentionally simple.
"""

from __future__ import annotations

import csv
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np


# =========================
# User settings
# =========================

# Cameras
CAM1_INDICES_TO_TRY = [1]
CAM2_INDICES_TO_TRY = [0]

CAPTURE_WIDTH: Optional[int] = None
CAPTURE_HEIGHT: Optional[int] = None

# Synchronization
# Best-effort: grab both, then retrieve both. If you still see drift,
# set FRAME_PAIR_MAX_DT_MS and reject pairs with larger time delta.
FRAME_PAIR_MAX_DT_MS: Optional[float] = None

# Motion detection (indoor / slower)
USE_RUNNING_BACKGROUND = True
BG_ALPHA = 0.02

# Prevent the foreground blob from being absorbed into the background.
# Frame-to-frame assist helps when the object pauses for a bit.
USE_FRAME_TO_FRAME_ASSIST = True
FF_DIFF_THRESHOLD = 8

# Mask behavior
# "frame" => show/track true motion only (won't stay white when object stops)
# "combined" => (bg OR frame) useful to keep seeing a stationary foreground blob
MASK_MODE = "frame"  # "frame" or "combined"

# Visualization
SHOW_MASK_OVERLAY = True
MASK_OVERLAY_ALPHA = 0.45

# Tracking box visualization
DRAW_TRACK_BOX = True
TRACK_BOX_SCALE = 1.2
TRACK_BOX_MIN_PX = 24
TRACK_BOX_MAX_PX = 220

# If set, forces a constant square size (pixels).
# Helps avoid "thin" looking boxes when motion mask is narrow.
TRACK_BOX_FIXED_PX: Optional[int] = 120

# Fill the square region lightly (looks nicer than just outline)
FILL_TRACK_BOX = True
FILL_BOX_ALPHA = 0.18

BLUR_KERNEL_SIZE = 5

# 50/60Hz lighting flicker compensation
# If your motion mask is noisy/"blurry" due to lights flickering,
# normalize illumination before differencing.
FLICKER_COMPENSATE = True
FLICKER_METHOD = "mean"  # "mean" or "highpass"
FLICKER_TARGET_MEAN = 120.0
FLICKER_MEAN_ALPHA = 0.05  # EMA update for target mean (0..1)
FLICKER_SCALE_CLIP = (0.6, 1.6)  # clamp brightness scaling
HIGHPASS_SIGMA = 15.0  # used only when FLICKER_METHOD="highpass"

# Additional illumination-shift cancellation during differencing.
# This specifically helps when the whole image (or rows) brighten/dim between frames.
ILLUM_SHIFT_COMPENSATE = True
ILLUM_SHIFT_MODE = "row"  # "global" or "row" or "col"

AUTO_THRESHOLD = True
AUTO_THRESHOLD_SIGMA = 4.0
THRESH_SCALE = 1.0
MIN_DIFF_THRESHOLD = 8
MAX_DIFF_THRESHOLD = 50
DIFF_THRESHOLD = 18  # used only if AUTO_THRESHOLD=False

# Detect even very small moving regions
MIN_MOTION_AREA_PX = 20
ROW_BAND_PX = 18

# Track multiple moving blobs (helps when a small projectile is present but not the biggest motion)
MAX_TRACK_BLOBS = 3

# Less aggressive morphology keeps tiny motion
MORPH_KERNEL_SIZE = 3
MORPH_OPEN_ITERS = 0
MORPH_CLOSE_ITERS = 1

# Trace smoothing
DEPTH_EMA_ALPHA = 0.20

# Voxel grid
VOXEL_SIZE_M = 0.05  # 5 cm voxels
MAX_POINTS_IN_MEMORY = 20000

# Live plots
PLOT_HISTORY_FRAMES = 450
PLOT_HEIGHT_PX = 220

PLOT_GAP_PX = 16

# Trail plot scaling (auto by default)
PLOT_AUTO_SCALE = True
PLOT_MIN_RANGE_M = 2.0
PLOT_MARGIN_FRAC = 0.15

# Saving
SAVE_DEBUG_IMAGES = True
OUT_ROOT = Path("calibration_output") / "motion_trace"

WINDOW_NAME = "Motion Trace + Voxels (q quit, r reset, t record, s snapshot)"

# Windows capture backend preference. MSMF can be flaky; DirectShow is often more stable.
CAMERA_BACKENDS: "tuple[int, ...]" = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)

AUTO_ROTATE_SWAPPED = True


# =========================
# Calibration (provided)
# =========================

# cam1 (fisheye)
K_FISHEYE_CAM1 = np.array(
    [[438.79959461, 0.0, 265.11808265], [0.0, 440.11111308, 328.91404463], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
D_FISHEYE_CAM1 = np.array([[-0.07965557], [0.02192719], [-0.09424158], [0.08575581]], dtype=np.float64)

# cam2 (fisheye) — your latest calibration
K_FISHEYE_CAM2 = np.array(
    [[430.17151878, 0.0, 220.69221584], [0.0, 431.86137628, 333.59101101], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
D_FISHEYE_CAM2 = np.array([[-0.0557067], [-0.07416441], [0.09832235], [-0.05159718]], dtype=np.float64)

# cam1 -> cam2
R_12 = np.array(
    [
        [0.98688712, 0.04466297, 0.15510977],
        [-0.04607111, 0.99892306, 0.0054936],
        [-0.15469737, -0.01256764, 0.98788197],
    ],
    dtype=np.float64,
)
T_12_M = np.array([[-0.97920212], [-0.02865887], [0.02723741]], dtype=np.float64)

# Distinct virtual pinhole intrinsics per camera (used for rectified maps)
K_PINHOLE_CAM1 = np.array(
    [[382.75119497, 0.0, 239.5], [0.0, 383.8951916, 319.5], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
K_PINHOLE_CAM2 = np.array(
    [[374.35126405, 0.0, 239.5], [0.0, 375.82184093, 319.5], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


# =========================
# Data structures
# =========================


@dataclass
class RectifyContext:
    w: int
    h: int
    map1x: np.ndarray
    map1y: np.ndarray
    map2x: np.ndarray
    map2y: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class TraceSample:
    t_s: float
    track_id: int
    X: float
    Y: float
    Z: float
    disparity: float
    uL: float
    vL: float
    uR: float
    vR: float


# =========================
# Helpers
# =========================


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _open_camera(indices: Sequence[int], label: str) -> cv2.VideoCapture:
    last_error: Optional[str] = None
    cap: Optional[cv2.VideoCapture] = None

    for idx in indices:
        for backend in CAMERA_BACKENDS:
            cap = cv2.VideoCapture(int(idx), int(backend))
            if cap.isOpened():
                backend_name = {
                    int(cv2.CAP_DSHOW): "DSHOW",
                    int(cv2.CAP_MSMF): "MSMF",
                    int(cv2.CAP_ANY): "ANY",
                }.get(int(backend), str(int(backend)))
                print(f"Using {label} camera index: {int(idx)} (backend={backend_name})")
                break
            last_error = (
                f"Tried {label} camera index {int(idx)} (backend={int(backend)}) but could not open it."
            )
            cap.release()
            cap = None

        if cap is not None and cap.isOpened():
            break

    if cap is None or not cap.isOpened():
        raise RuntimeError((last_error or f"Could not open {label} camera.") + " Check permissions.")

    if CAPTURE_WIDTH is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(CAPTURE_WIDTH))
    if CAPTURE_HEIGHT is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(CAPTURE_HEIGHT))

    # Reduce internal buffering if backend supports it
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    return cap


def _read_synced_pair(cap1: cv2.VideoCapture, cap2: cv2.VideoCapture) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Best-effort synchronized read.

    Returns: (frame1, frame2, t1_s, t2_s) timestamps from perf_counter.

    Strategy:
    - cap1.grab(); cap2.grab(); then retrieve both.
    """

    if not cap1.grab():
        raise RuntimeError("Failed grab cam1")
    if not cap2.grab():
        raise RuntimeError("Failed grab cam2")

    ok1, f1 = cap1.retrieve()
    t1 = time.perf_counter()
    ok2, f2 = cap2.retrieve()
    t2 = time.perf_counter()

    if not ok1 or f1 is None:
        raise RuntimeError("Failed retrieve cam1")
    if not ok2 or f2 is None:
        raise RuntimeError("Failed retrieve cam2")

    if FRAME_PAIR_MAX_DT_MS is not None:
        dt_ms = abs(t2 - t1) * 1000.0
        if dt_ms > float(FRAME_PAIR_MAX_DT_MS):
            # Treat as a dropped pair. Caller can just continue.
            raise RuntimeError(f"Unsynced pair dt={dt_ms:.1f}ms (limit {FRAME_PAIR_MAX_DT_MS}ms)")

    return f1, f2, t1, t2


def _build_rectify_context(image_size: Tuple[int, int]) -> RectifyContext:
    w, h = image_size

    r1 = np.eye(3, dtype=np.float64)
    r2 = np.eye(3, dtype=np.float64)
    p1 = np.zeros((3, 4), dtype=np.float64)
    p2 = np.zeros((3, 4), dtype=np.float64)
    q = np.zeros((4, 4), dtype=np.float64)

    cv2.fisheye.stereoRectify(
        K1=K_FISHEYE_CAM1,
        D1=D_FISHEYE_CAM1,
        K2=K_FISHEYE_CAM2,
        D2=D_FISHEYE_CAM2,
        imageSize=(w, h),
        R=R_12,
        tvec=T_12_M,
        R1=r1,
        R2=r2,
        P1=p1,
        P2=p2,
        Q=q,
        flags=cv2.CALIB_ZERO_DISPARITY,
        newImageSize=(w, h),
        balance=0.0,
        fov_scale=1.0,
    )

    map1x, map1y = cv2.fisheye.initUndistortRectifyMap(
        K=K_FISHEYE_CAM1,
        D=D_FISHEYE_CAM1,
        R=r1,
        P=K_PINHOLE_CAM1,
        size=(w, h),
        m1type=cv2.CV_16SC2,
    )
    map2x, map2y = cv2.fisheye.initUndistortRectifyMap(
        K=K_FISHEYE_CAM2,
        D=D_FISHEYE_CAM2,
        R=r2,
        P=K_PINHOLE_CAM2,
        size=(w, h),
        m1type=cv2.CV_16SC2,
    )

    # Use left pinhole intrinsics for depth and backprojection
    fx = float(K_PINHOLE_CAM1[0, 0])
    fy = float(K_PINHOLE_CAM1[1, 1])
    cx = float(K_PINHOLE_CAM1[0, 2])
    cy = float(K_PINHOLE_CAM1[1, 2])

    return RectifyContext(w=w, h=h, map1x=map1x, map1y=map1y, map2x=map2x, map2y=map2y, fx=fx, fy=fy, cx=cx, cy=cy)


def _preprocess_gray(gray: np.ndarray) -> np.ndarray:
    if BLUR_KERNEL_SIZE and int(BLUR_KERNEL_SIZE) >= 3:
        k = int(BLUR_KERNEL_SIZE)
        if k % 2 == 0:
            k += 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)
    return gray


class _FlickerCompensator:
    def __init__(self, target_mean: float = 120.0):
        self.target_mean = float(target_mean)

    def apply(self, gray_u8: np.ndarray) -> np.ndarray:
        if not FLICKER_COMPENSATE:
            return gray_u8

        if FLICKER_METHOD == "highpass":
            # Remove slow illumination variations (keeps edges/motion)
            blur = cv2.GaussianBlur(gray_u8, (0, 0), float(HIGHPASS_SIGMA))
            hp = cv2.subtract(gray_u8, blur)
            hp = cv2.add(hp, 128)  # re-center
            return hp

        # Default: normalize global brightness (fast)
        m = float(np.mean(gray_u8))
        if not np.isfinite(m) or m < 1e-6:
            return gray_u8

        # EMA update target mean so it adapts slowly
        a = float(FLICKER_MEAN_ALPHA)
        self.target_mean = (1.0 - a) * float(self.target_mean) + a * m

        scale = float(self.target_mean) / m
        lo, hi = FLICKER_SCALE_CLIP
        scale = float(np.clip(scale, float(lo), float(hi)))
        out = np.clip(gray_u8.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        return out


def _robust_threshold_from_diff(diff_u8: np.ndarray) -> float:
    if not AUTO_THRESHOLD:
        return float(DIFF_THRESHOLD)

    diff_f = diff_u8.astype(np.float32)
    med = float(np.median(diff_f))
    mad = float(np.median(np.abs(diff_f - med)))
    sigma = 1.4826 * mad
    thr = med + float(AUTO_THRESHOLD_SIGMA) * sigma
    thr *= float(THRESH_SCALE)
    thr = float(np.clip(thr, float(MIN_DIFF_THRESHOLD), float(MAX_DIFF_THRESHOLD)))
    return thr


def _absdiff_illum_compensated(a_u8: np.ndarray, b_u8: np.ndarray) -> np.ndarray:
    """Absolute difference with illumination shift cancelled.

    Flicker can look like a constant offset between frames (global) or per-row offset
    (banding). We remove that offset before taking abs().
    """

    if not ILLUM_SHIFT_COMPENSATE:
        return cv2.absdiff(a_u8, b_u8)

    a = a_u8.astype(np.int16)
    b = b_u8.astype(np.int16)
    d = a - b  # signed

    if ILLUM_SHIFT_MODE == "row":
        # Per-row median offset (horizontal banding)
        off = np.median(d, axis=1, keepdims=True)
        d = d - off
    elif ILLUM_SHIFT_MODE == "col":
        # Per-column median offset (vertical banding)
        off = np.median(d, axis=0, keepdims=True)
        d = d - off
    else:
        # Global median offset (global brightness pumping)
        off = float(np.median(d))
        d = d - off

    d = np.abs(d)
    return np.clip(d, 0, 255).astype(np.uint8)


def _motion_mask_from_background(bg_gray_f32: np.ndarray, gray: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    bg_u8 = cv2.convertScaleAbs(bg_gray_f32)
    diff = _absdiff_illum_compensated(gray, bg_u8)
    thr = _robust_threshold_from_diff(diff)
    _, mask = cv2.threshold(diff, int(round(thr)), 255, cv2.THRESH_BINARY)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE))
    if int(MORPH_OPEN_ITERS) > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=int(MORPH_OPEN_ITERS))
    if int(MORPH_CLOSE_ITERS) > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=int(MORPH_CLOSE_ITERS))

    alpha = float(BG_ALPHA)
    inv = mask == 0
    if np.any(inv):
        gray_f32 = gray.astype(np.float32)
        bg_gray_f32[inv] = (1.0 - alpha) * bg_gray_f32[inv] + alpha * gray_f32[inv]

    return mask, thr, bg_gray_f32


def _motion_mask_frame_to_frame(prev_gray: np.ndarray, gray: np.ndarray) -> np.ndarray:
    diff = _absdiff_illum_compensated(gray, prev_gray)
    _, mask = cv2.threshold(diff, int(FF_DIFF_THRESHOLD), 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE))
    if int(MORPH_OPEN_ITERS) > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=int(MORPH_OPEN_ITERS))
    if int(MORPH_CLOSE_ITERS) > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=int(MORPH_CLOSE_ITERS))
    return mask


def _update_background(bg_gray_f32: np.ndarray, gray: np.ndarray, exclude_mask: np.ndarray) -> np.ndarray:
    alpha = float(BG_ALPHA)
    inv = exclude_mask == 0
    if np.any(inv):
        gray_f32 = gray.astype(np.float32)
        bg_gray_f32[inv] = (1.0 - alpha) * bg_gray_f32[inv] + alpha * gray_f32[inv]
    return bg_gray_f32


def _overlay_mask(frame_bgr: np.ndarray, mask_u8: np.ndarray, color_bgr=(0, 0, 255), alpha: float = 0.45) -> np.ndarray:
    """Return a copy of frame with mask region tinted."""
    if mask_u8 is None:
        return frame_bgr
    if mask_u8.ndim != 2:
        return frame_bgr
    if not np.any(mask_u8):
        return frame_bgr

    out = frame_bgr.copy()
    overlay = out.copy()
    overlay[mask_u8 > 0] = color_bgr
    out = cv2.addWeighted(overlay, float(alpha), out, float(1.0 - alpha), 0.0)
    return out


def _overlay_square(frame_bgr: np.ndarray, x0: int, y0: int, x1: int, y1: int, color_bgr, alpha: float) -> np.ndarray:
    out = frame_bgr.copy()
    overlay = out.copy()
    overlay[y0:y1, x0:x1] = color_bgr
    out = cv2.addWeighted(overlay, float(alpha), out, float(1.0 - alpha), 0.0)
    return out


def _largest_blob_centroid(mask: np.ndarray) -> Optional[Tuple[Tuple[float, float], float]]:
    contours, _hier = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best = None
    best_area = 0.0
    for c in contours:
        area = float(cv2.contourArea(c))
        if area > best_area:
            best_area = area
            best = c

    if best is None or best_area < float(MIN_MOTION_AREA_PX):
        return None

    m = cv2.moments(best)
    if abs(m.get("m00", 0.0)) < 1e-9:
        return None

    cx = float(m["m10"] / m["m00"])
    cy = float(m["m01"] / m["m00"])
    return (cx, cy), best_area


def _largest_blob_stats(mask: np.ndarray) -> Optional[Tuple[Tuple[float, float], float, Tuple[int, int, int, int]]]:
    """Returns ((cx, cy), area, (x, y, w, h)) for largest blob."""
    contours, _hier = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best = None
    best_area = 0.0
    for c in contours:
        area = float(cv2.contourArea(c))
        if area > best_area:
            best_area = area
            best = c

    if best is None or best_area < float(MIN_MOTION_AREA_PX):
        return None

    m = cv2.moments(best)
    if abs(m.get("m00", 0.0)) < 1e-9:
        return None

    cx = float(m["m10"] / m["m00"])
    cy = float(m["m01"] / m["m00"])
    x, y, w, h = cv2.boundingRect(best)
    return (cx, cy), best_area, (int(x), int(y), int(w), int(h))


def _top_blob_stats(mask: np.ndarray, max_n: int) -> "list[Tuple[Tuple[float, float], float, Tuple[int, int, int, int]]]":
    """Return up to max_n blobs sorted by area desc.

    Each item: ((cx, cy), area, (x,y,w,h)).
    """

    contours, _hier = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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


def _centroid_in_row_band(mask: np.ndarray, y_center: float, band: int) -> Optional[Tuple[Tuple[float, float], float]]:
    h, w = mask.shape[:2]
    y0 = max(0, int(round(y_center - band)))
    y1 = min(h, int(round(y_center + band + 1)))
    band_mask = np.zeros_like(mask)
    band_mask[y0:y1, :] = mask[y0:y1, :]
    return _largest_blob_centroid(band_mask)


def _triangulate_point(
    uL: float,
    vL: float,
    uR: float,
    vR: float,
    ctx: RectifyContext,
    baseline_m: float,
) -> Optional[Tuple[float, float, float, float]]:
    d = float(uL - uR)
    if d <= 0.5:
        return None
    Z = (float(ctx.fx) * float(baseline_m)) / d
    x = (float(uL) - float(ctx.cx)) / float(ctx.fx)
    y = (float(vL) - float(ctx.cy)) / float(ctx.fy)
    X = x * Z
    Y = y * Z
    return X, Y, Z, d


def _voxel_index(p: Tuple[float, float, float], voxel_size_m: float) -> Tuple[int, int, int]:
    X, Y, Z = p
    vs = float(voxel_size_m)
    return (int(np.floor(X / vs)), int(np.floor(Y / vs)), int(np.floor(Z / vs)))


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
    """Draw YZ trail (auto-scaled, square aspect).

    pts contains (Y_m, Z_m).
    Plot axes:
      - horizontal: Z (forward)
      - vertical:   Y
    """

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

    # Layout: draw into a square plotting region so the trajectory isn't stretched.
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

    # Outer frame
    cv2.rectangle(plot, (0, 0), (plot_w - 1, h - 1), (80, 80, 80), 1)
    # Square plot frame
    cv2.rectangle(plot, (x0, y0), (x1, y1), (110, 110, 110), 2)
    cv2.putText(
        plot,
        "YZ trail (Z horiz, Y vert)",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )

    # Draw center lines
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
        u = _u_from_z(float(z))
        v = _v_from_y(float(y))
        u = int(np.clip(u, x0, x1))
        v = int(np.clip(v, y0, y1))
        px.append((u, v))

    if len(px) >= 2:
        cv2.polylines(plot, [np.array(px, dtype=np.int32)], False, (0, 255, 0), 2)
        cv2.circle(plot, px[-1], 5, (0, 255, 255), -1)

    # Axis labels
    cv2.putText(
        plot,
        f"Z[{z_min:.1f},{z_max:.1f}]m  Y[{y_min:.1f},{y_max:.1f}]m",
        (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (180, 180, 180),
        2,
        cv2.LINE_AA,
    )
    return plot


def _draw_xz_trail_fixed(plot_w: int, pts: "deque[Tuple[float, float]]") -> np.ndarray:
    """Draw XZ trail (auto-scaled, square aspect).

    pts contains (X_m, Z_m).
    Plot axes:
      - horizontal: X
      - vertical:   Z
    """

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
    cv2.putText(
        plot,
        "XZ trail",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )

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

    cv2.putText(
        plot,
        f"X[{x_min:.1f},{x_max:.1f}]m  Z[{z_min:.1f},{z_max:.1f}]m",
        (10, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (180, 180, 180),
        2,
        cv2.LINE_AA,
    )
    return plot


def _draw_z_time(plot_w: int, tz: "deque[Tuple[float, float]]") -> np.ndarray:
    """Draw Z vs time for recent samples."""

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

    # Time range: last ~10 seconds or whatever exists
    t_min = float(max(0.0, ts.max() - 10.0))
    t_max = float(ts.max())
    if t_max - t_min < 1e-6:
        t_max = t_min + 1.0

    # plot rect (not square)
    x0, y0, x1, y1 = 30, 40, plot_w - 20, plot_h - 30
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)

    pts = []
    for t, z in zip(ts, zs):
        if t < t_min:
            continue
        tn = (t - t_min) / (t_max - t_min)
        zn = (z - z_min) / (z_max - z_min)
        tn = float(np.clip(tn, 0.0, 1.0))
        zn = float(np.clip(zn, 0.0, 1.0))
        u = int(round(x0 + tn * (w - 1)))
        v = int(round(y1 - zn * (h - 1)))
        pts.append((u, v))

    if len(pts) >= 2:
        cv2.polylines(plot, [np.array(pts, dtype=np.int32)], False, (0, 255, 0), 2)
        cv2.circle(plot, pts[-1], 4, (0, 255, 255), -1)

    cv2.putText(
        plot,
        f"t[{t_min:.1f},{t_max:.1f}]s  Z[{z_min:.1f},{z_max:.1f}]m",
        (10, plot_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (180, 180, 180),
        2,
        cv2.LINE_AA,
    )
    return plot


def _compose_plots(total_w: int, yz_pts, xz_pts, tz_pts) -> np.ndarray:
    """Compose YZ (square), XZ (square), and Z-vs-time side-by-side."""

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


def _save_session(out_dir: Path, samples: Sequence[TraceSample], voxels: Dict[Tuple[int, int, int], int], voxel_size_m: float) -> None:
    _ensure_dir(out_dir)

    # CSV
    csv_path = out_dir / "trace.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "track_id", "X_m", "Y_m", "Z_m", "disparity_px", "uL", "vL", "uR", "vR"])
        for s in samples:
            w.writerow([s.t_s, int(s.track_id), s.X, s.Y, s.Z, s.disparity, s.uL, s.vL, s.uR, s.vR])

    # NPZ trace
    if samples:
        t_s = np.array([s.t_s for s in samples], dtype=np.float64)
        track_id = np.array([int(s.track_id) for s in samples], dtype=np.int32)
        xyz = np.array([[s.X, s.Y, s.Z] for s in samples], dtype=np.float64)
        disp = np.array([s.disparity for s in samples], dtype=np.float64)
        uv = np.array([[s.uL, s.vL, s.uR, s.vR] for s in samples], dtype=np.float64)
    else:
        t_s = np.zeros((0,), dtype=np.float64)
        track_id = np.zeros((0,), dtype=np.int32)
        xyz = np.zeros((0, 3), dtype=np.float64)
        disp = np.zeros((0,), dtype=np.float64)
        uv = np.zeros((0, 4), dtype=np.float64)

    np.savez_compressed(out_dir / "trace.npz", t_s=t_s, track_id=track_id, xyz_m=xyz, disparity_px=disp, uv=uv)

    # Sparse voxels
    if voxels:
        idx = np.array(list(voxels.keys()), dtype=np.int32)
        counts = np.array([voxels[k] for k in voxels.keys()], dtype=np.int32)
    else:
        idx = np.zeros((0, 3), dtype=np.int32)
        counts = np.zeros((0,), dtype=np.int32)

    np.savez_compressed(out_dir / "voxels.npz", voxel_size_m=float(voxel_size_m), ijk=idx, counts=counts)

    print(f"Saved session to: {out_dir}")


def main() -> int:
    cap1 = _open_camera(CAM1_INDICES_TO_TRY, "cam1")
    cap2 = _open_camera(CAM2_INDICES_TO_TRY, "cam2")

    baseline_m = float(np.linalg.norm(T_12_M.reshape(3)))

    rectify_ctx: Optional[RectifyContext] = None

    bg_l: Optional[np.ndarray] = None
    bg_r: Optional[np.ndarray] = None

    prev_l: Optional[np.ndarray] = None
    prev_r: Optional[np.ndarray] = None

    flicker_l = _FlickerCompensator(target_mean=float(FLICKER_TARGET_MEAN))
    flicker_r = _FlickerCompensator(target_mean=float(FLICKER_TARGET_MEAN))

    recording = True

    samples: deque[TraceSample] = deque(maxlen=int(MAX_POINTS_IN_MEMORY))
    yz_trail: deque[Tuple[float, float]] = deque(maxlen=int(PLOT_HISTORY_FRAMES))
    xz_trail: deque[Tuple[float, float]] = deque(maxlen=int(PLOT_HISTORY_FRAMES))
    zt_hist: deque[Tuple[float, float]] = deque(maxlen=int(PLOT_HISTORY_FRAMES))
    voxels: Dict[Tuple[int, int, int], int] = {}

    depth_ema: Optional[float] = None

    session_dir = OUT_ROOT / time.strftime("%Y%m%d_%H%M%S")
    _ensure_dir(session_dir)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    frame_id = 0

    try:
        while True:
            try:
                f1, f2, t1, t2 = _read_synced_pair(cap1, cap2)
            except RuntimeError as e:
                # If we're enforcing dt threshold, skip unsynced pairs.
                msg = str(e)
                if msg.startswith("Unsynced pair"):
                    continue
                raise

            if f1.shape[:2] != f2.shape[:2]:
                if AUTO_ROTATE_SWAPPED:
                    h1, w1 = f1.shape[:2]
                    h2, w2 = f2.shape[:2]
                    if h1 == w2 and w1 == h2:
                        f2_cw = cv2.rotate(f2, cv2.ROTATE_90_CLOCKWISE)
                        if f2_cw.shape[:2] == f1.shape[:2]:
                            f2 = f2_cw
                        else:
                            f2_ccw = cv2.rotate(f2, cv2.ROTATE_90_COUNTERCLOCKWISE)
                            if f2_ccw.shape[:2] == f1.shape[:2]:
                                f2 = f2_ccw

                if f1.shape[:2] != f2.shape[:2]:
                    raise RuntimeError(f"Resolution mismatch: cam1={f1.shape[:2]} cam2={f2.shape[:2]}")

            h, w = f1.shape[:2]
            if rectify_ctx is None:
                rectify_ctx = _build_rectify_context((w, h))

            # Rectify
            left = cv2.remap(f1, rectify_ctx.map1x, rectify_ctx.map1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            right = cv2.remap(f2, rectify_ctx.map2x, rectify_ctx.map2y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

            gl = _preprocess_gray(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY))
            gr = _preprocess_gray(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY))

            # Flicker compensation BEFORE motion detection
            gl = flicker_l.apply(gl)
            gr = flicker_r.apply(gr)

            if bg_l is None:
                bg_l = gl.astype(np.float32)
            if bg_r is None:
                bg_r = gr.astype(np.float32)

            mL_bg, thrL, _bg_l_tmp = _motion_mask_from_background(bg_l, gl)
            mR_bg, thrR, _bg_r_tmp = _motion_mask_from_background(bg_r, gr)

            if USE_FRAME_TO_FRAME_ASSIST and prev_l is not None and prev_r is not None:
                mL_ff = _motion_mask_frame_to_frame(prev_l, gl)
                mR_ff = _motion_mask_frame_to_frame(prev_r, gr)
                if MASK_MODE == "combined":
                    mL = cv2.bitwise_or(mL_bg, mL_ff)
                    mR = cv2.bitwise_or(mR_bg, mR_ff)
                else:
                    # Motion-only mask (does not remain white when object stops)
                    mL = mL_ff
                    mR = mR_ff
            else:
                # Without previous frames, fall back to bg mask for one frame.
                mL = mL_bg
                mR = mR_bg

            # Update background only where there is no motion (keeps bg stable during motion).
            bg_l = _update_background(bg_l, gl, mL)
            bg_r = _update_background(bg_r, gr, mR)

            thr_used = float(max(thrL, thrR))

            left_vis = left
            right_vis = right
            if SHOW_MASK_OVERLAY:
                left_vis = _overlay_mask(left_vis, mL, color_bgr=(0, 0, 255), alpha=float(MASK_OVERLAY_ALPHA))
                right_vis = _overlay_mask(right_vis, mR, color_bgr=(0, 0, 255), alpha=float(MASK_OVERLAY_ALPHA))

            overlay = np.hstack([left_vis.copy(), right_vis.copy()])

            depth_m: Optional[float] = None
            p_cam: Optional[Tuple[float, float, float]] = None
            dpx: Optional[float] = None
            uv: Optional[Tuple[float, float, float, float]] = None

            left_blobs = _top_blob_stats(mL, int(MAX_TRACK_BLOBS))
            right_blobs = _top_blob_stats(mR, int(max(8, int(MAX_TRACK_BLOBS) * 4)))
            used_right: set[int] = set()
            mL_color = cv2.cvtColor(mL, cv2.COLOR_GRAY2BGR)
            mR_color = cv2.cvtColor(mR, cv2.COLOR_GRAY2BGR)
            masks_row = np.hstack([mL_color, mR_color])

            if left_blobs:
                colors = [(0, 255, 255), (255, 180, 0), (255, 0, 180)]

                for track_id, blob in enumerate(left_blobs[: int(MAX_TRACK_BLOBS)]):
                    (uL, vL), _areaL, (_bx, _by, bw, bh) = blob

                    if TRACK_BOX_FIXED_PX is not None:
                        track_side_px = int(TRACK_BOX_FIXED_PX)
                    else:
                        track_side_px = int(round(float(max(bw, bh)) * float(TRACK_BOX_SCALE)))

                    col = colors[int(track_id) % len(colors)]

                    # Draw left square for this candidate
                    if DRAW_TRACK_BOX:
                        s_px = track_side_px if track_side_px is not None else 80
                        x0, y0, x1, y1 = _square_box_from_center(uL, vL, s_px, w, h)
                        if FILL_TRACK_BOX:
                            left_vis = _overlay_square(left_vis, x0, y0, x1, y1, color_bgr=col, alpha=float(FILL_BOX_ALPHA))
                        overlay = np.hstack([left_vis.copy(), right_vis.copy()])
                        cv2.rectangle(overlay, (x0, y0), (x1, y1), col, 2)
                        cv2.putText(
                            overlay,
                            f"{track_id}",
                            (x0 + 4, max(18, y0 + 18)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            col,
                            2,
                            cv2.LINE_AA,
                        )

                    # Match a distinct right blob within an epipolar row band.
                    best_i: Optional[int] = None
                    best_cost = float("inf")
                    for i, rblob in enumerate(right_blobs):
                        if i in used_right:
                            continue
                        (uR_c, vR_c), _areaR_c, _bb = rblob
                        if abs(float(vR_c) - float(vL)) > float(ROW_BAND_PX):
                            continue
                        if float(uL) - float(uR_c) <= 0.5:
                            continue
                        cost = abs(float(uR_c) - float(uL))
                        if cost < best_cost:
                            best_cost = cost
                            best_i = int(i)

                    if best_i is None:
                        continue

                    used_right.add(int(best_i))
                    (uR, vR), _areaR = right_blobs[int(best_i)][0], right_blobs[int(best_i)][1]

                    # Draw right square
                    if DRAW_TRACK_BOX:
                        s_px = track_side_px if track_side_px is not None else 80
                        x0r, y0r, x1r, y1r = _square_box_from_center(uR, vR, s_px, w, h)
                        if FILL_TRACK_BOX:
                            right_vis2 = _overlay_square(right_vis, x0r, y0r, x1r, y1r, color_bgr=col, alpha=float(FILL_BOX_ALPHA))
                        else:
                            right_vis2 = right_vis
                        overlay = np.hstack([left_vis.copy(), right_vis2.copy()])
                        cv2.rectangle(overlay, (x0r + w, y0r), (x1r + w, y1r), col, 2)

                    tri = _triangulate_point(uL, vL, uR, vR, rectify_ctx, baseline_m)
                    if tri is None:
                        continue

                    X, Y, Z, d = tri
                    depth_m = float(Z)
                    p_cam = (float(X), float(Y), float(Z))
                    dpx = float(d)
                    uv = (float(uL), float(vL), float(uR), float(vR))

                    if depth_ema is None:
                        depth_ema = depth_m
                    else:
                        a = float(DEPTH_EMA_ALPHA)
                        depth_ema = (1.0 - a) * float(depth_ema) + a * depth_m

                    # Draw centroids
                    cv2.circle(overlay, (int(round(uL)), int(round(vL))), 6, (0, 255, 0), -1)
                    cv2.circle(overlay, (int(round(uR + w)), int(round(vR))), 6, (0, 255, 0), -1)

                    if recording:
                        ts = 0.5 * (t1 + t2)
                        s = TraceSample(
                            t_s=float(ts),
                            track_id=int(track_id),
                            X=float(X),
                            Y=float(Y),
                            Z=float(Z),
                            disparity=float(d),
                            uL=float(uL),
                            vL=float(vL),
                            uR=float(uR),
                            vR=float(vR),
                        )
                        samples.append(s)
                        yz_trail.append((float(Y), float(Z)))
                        xz_trail.append((float(X), float(Z)))
                        zt_hist.append((float(ts), float(Z)))

                        vox = _voxel_index((float(X), float(Y), float(Z)), float(VOXEL_SIZE_M))
                        voxels[vox] = int(voxels.get(vox, 0) + 1)

            # Compose UI
            overlay = np.vstack([overlay, masks_row])

            plots = _compose_plots(overlay.shape[1], yz_trail, xz_trail, zt_hist)
            overlay = np.vstack([overlay, plots])

            status = "REC" if recording else "PAUSE"
            cv2.putText(
                overlay,
                (
                    f"{status} | baseline={baseline_m:.3f}m  fx={rectify_ctx.fx:.1f}px  thr={thr_used:.1f}  "
                    f"vox={len(voxels)}  pts={len(samples)}  voxel={VOXEL_SIZE_M:.3f}m"
                ),
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if p_cam is not None and depth_m is not None and dpx is not None:
                X, Y, Z = p_cam
                cv2.putText(
                    overlay,
                    f"XYZ (cam1 rect) [m]: X={X:+.3f} Y={Y:+.3f} Z={Z:+.3f}  (disp={dpx:.1f}px)  Z_ema={depth_ema:.3f}m",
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

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                bg_l = None
                bg_r = None
                prev_l = None
                prev_r = None
                flicker_l = _FlickerCompensator(target_mean=float(FLICKER_TARGET_MEAN))
                flicker_r = _FlickerCompensator(target_mean=float(FLICKER_TARGET_MEAN))
                samples.clear()
                yz_trail.clear()
                xz_trail.clear()
                zt_hist.clear()
                voxels.clear()
                depth_ema = None
                print("Reset background and cleared trace.")
            if key == ord("t"):
                recording = not recording
                print(f"Recording: {recording}")
            if key == ord("s"):
                snap = session_dir / f"snapshot_{frame_id:06d}"
                if SAVE_DEBUG_IMAGES:
                    cv2.imwrite(str(snap.with_suffix("_rectified.png")), np.hstack([left, right]))
                    cv2.imwrite(str(snap.with_suffix("_masks.png")), masks_row)
                    cv2.imwrite(str(snap.with_suffix("_overlay.png")), overlay)
                _save_session(session_dir, list(samples), voxels, float(VOXEL_SIZE_M))

            frame_id += 1

            # Update prev for frame-to-frame assist
            prev_l = gl
            prev_r = gr

    finally:
        cap1.release()
        cap2.release()
        cv2.destroyAllWindows()

    _save_session(session_dir, list(samples), voxels, float(VOXEL_SIZE_M))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
