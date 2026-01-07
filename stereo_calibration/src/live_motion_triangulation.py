"""live_motion_triangulation.py

Triangulate distance to a moving object using:
- Motion detection via absolute brightness difference (per camera)
- Stereo rectification (fisheye -> pinhole rectified)
- Simple blob centroid matching along epipolar lines

This is intentionally simpler than a dense depth map:
- We compute ONE distance for the dominant moving blob.

Given calibration (your values):
- Fisheye intrinsics: K_fisheye, D_fisheye
- Stereo extrinsics cam1->cam2: R, T (meters)
- Virtual pinhole intrinsics: K_new (used only as a reference; rectification will compute P1/P2)

Distance model (rectified pinhole):
- disparity d = u_left - u_right
- depth Z (meters) = fx * baseline / d
  where fx comes from rectified projection P1[0,0]

Controls
- q : quit
- r : reset background (clears previous frames)

Compatibility
- Python 3.9+
- OpenCV >= 4.5
- NumPy only
"""

from __future__ import annotations
from pathlib import Path
from collections import deque
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


# =========================
# User settings
# =========================

# Cameras
CAM1_INDICES_TO_TRY = [2, 0]
CAM2_INDICES_TO_TRY = [1, 3]

CAPTURE_WIDTH: Optional[int] = None
CAPTURE_HEIGHT: Optional[int] = None

# Motion detection (tuned for indoor + slower motion)
#
# For slower movement, frame-to-frame absdiff often becomes too small.
# Instead, we keep a slowly-updating running background and diff against that.
USE_RUNNING_BACKGROUND = True
BG_ALPHA = 0.02  # background update rate (smaller = slower update)

# If the moving object becomes part of the background (e.g., it pauses),
# this frame-to-frame assist helps re-detect motion when it moves again.
USE_FRAME_TO_FRAME_ASSIST = True
FF_DIFF_THRESHOLD = 10  # lower => more sensitive to small motion

# Mask behavior
MASK_MODE = "frame"  # "frame" or "combined"

# Visualization
SHOW_MASK_OVERLAY = True
MASK_OVERLAY_ALPHA = 0.45

# Tracking box visualization
DRAW_TRACK_BOX = True
TRACK_BOX_SCALE = 1.2
TRACK_BOX_MIN_PX = 24
TRACK_BOX_MAX_PX = 220

TRACK_BOX_FIXED_PX: Optional[int] = 120
FILL_TRACK_BOX = True
FILL_BOX_ALPHA = 0.18

# Pre-filtering (reduces sensor noise / flicker false positives)
BLUR_KERNEL_SIZE = 5  # odd number; set 0 to disable

# 50/60Hz lighting flicker compensation
FLICKER_COMPENSATE = True
FLICKER_METHOD = "mean"  # "mean" or "highpass"
FLICKER_TARGET_MEAN = 120.0
FLICKER_MEAN_ALPHA = 0.05
FLICKER_SCALE_CLIP = (0.6, 1.6)
HIGHPASS_SIGMA = 15.0

# Additional illumination-shift cancellation during differencing.
# Helps when flicker shows up as global brightness pumping or row banding.
ILLUM_SHIFT_COMPENSATE = True
ILLUM_SHIFT_MODE = "row"  # "global" or "row" or "col"

# Thresholding
AUTO_THRESHOLD = True
AUTO_THRESHOLD_SIGMA = 4.0  # threshold = median(diff) + sigma * MAD
MIN_DIFF_THRESHOLD = 8
MAX_DIFF_THRESHOLD = 50
DIFF_THRESHOLD = 18  # used only if AUTO_THRESHOLD=False

# Make the detector more/less sensitive by scaling the threshold.
# < 1.0 => more sensitive (detect smaller differences)
# > 1.0 => less sensitive
THRESH_SCALE = 1.0

MIN_MOTION_AREA_PX = 500  # reject tiny blobs
ROW_BAND_PX = 10  # +/- pixels around left centroid row when searching right centroid

# Post-processing for mask
MORPH_KERNEL_SIZE = 5

# Optional saving
SAVE_DEBUG_FRAMES = True
DEBUG_DIR = Path("calibration_output") / "motion_triangulation"

# Depth graph
PLOT_HISTORY_FRAMES = 240
PLOT_HEIGHT_PX = 120
DEPTH_EMA_ALPHA = 0.15  # 0..1; higher = follows changes faster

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

# (Not required for rectification, but kept for reference.)
K_NEW_REFERENCE = np.array(
    [[382.75119497, 0.0, 239.5], [0.0, 383.8951916, 319.5], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)

# If you have different pinhole (virtual) intrinsics per camera, put them here.
# These are used as the rectified pinhole projection K when generating maps.
K_PINHOLE_CAM1 = K_NEW_REFERENCE
K_PINHOLE_CAM2 = np.array(
    [[374.35126405, 0.0, 239.5], [0.0, 375.82184093, 319.5], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)

WINDOW_NAME = "Motion Triangulation (q quit, r reset)"

# Windows capture backend preference. MSMF can be flaky; DirectShow is often more stable.
# We also try the default backend (no explicit backend) first.
CAMERA_BACKENDS: "tuple[object, ...]" = ("DEFAULT", cv2.CAP_DSHOW, cv2.CAP_MSMF)

# If the preferred index lists fail (Windows sometimes reshuffles), scan indices 0..N.
FALLBACK_SCAN_ENABLED = False
FALLBACK_SCAN_MAX_INDEX = 10

# Some camera drivers report swapped width/height (portrait vs landscape).
AUTO_ROTATE_SWAPPED = True


# =========================
# Helpers
# =========================


def _configure_capture(cap: cv2.VideoCapture) -> None:
    if CAPTURE_WIDTH is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(CAPTURE_WIDTH))
    if CAPTURE_HEIGHT is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(CAPTURE_HEIGHT))

    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass


def _warmup_read(cap: cv2.VideoCapture, warmup_frames: int = 10) -> bool:
    for _ in range(int(warmup_frames)):
        ok, frame = cap.read()
        if ok and frame is not None:
            return True
        cv2.waitKey(1)
    return False


def _try_open_one(idx: int, label: str) -> Optional[Tuple[cv2.VideoCapture, int, str]]:
    for backend in CAMERA_BACKENDS:
        if backend == "DEFAULT":
            cap = cv2.VideoCapture(int(idx))
            backend_name = "DEFAULT"
        else:
            cap = cv2.VideoCapture(int(idx), int(backend))
            backend_name = {int(cv2.CAP_DSHOW): "DSHOW", int(cv2.CAP_MSMF): "MSMF"}.get(int(backend), str(int(backend)))

        if not cap.isOpened():
            cap.release()
            continue

        _configure_capture(cap)
        # Some Windows stacks need time to start delivering frames; don't reject too early.
        if not _warmup_read(cap, warmup_frames=20):
            print(f"Warning: {label} index {int(idx)} opened (backend={backend_name}) but warmup read failed; will retry in main loop.")

        print(f"Using {label} camera index: {int(idx)} (backend={backend_name})")
        return cap, int(idx), backend_name

    return None


def _open_camera(indices: Sequence[int], label: str, avoid: Optional[set[int]] = None) -> Tuple[cv2.VideoCapture, int]:
    last_error: Optional[str] = None
    avoid = avoid or set()

    for idx in indices:
        if int(idx) in avoid:
            continue
        opened = _try_open_one(int(idx), label)
        if opened is not None:
            cap, selected_idx, _backend_name = opened
            return cap, selected_idx
        last_error = f"Tried {label} camera index {int(idx)} but could not open it (or could not read frames)."

    if FALLBACK_SCAN_ENABLED:
        for idx in range(0, int(FALLBACK_SCAN_MAX_INDEX) + 1):
            if int(idx) in avoid:
                continue
            opened = _try_open_one(int(idx), label)
            if opened is not None:
                cap, selected_idx, _backend_name = opened
                return cap, selected_idx
        last_error = last_error or f"Fallback scan 0..{int(FALLBACK_SCAN_MAX_INDEX)} found no working camera for {label}."

    raise RuntimeError((last_error or f"Could not open {label} camera.") + " Check permissions / camera in use.")


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _rectify_maps(image_size: Tuple[int, int]):
    """Build rectification maps and projection matrices."""

    w, h = image_size

    r1 = np.eye(3, dtype=np.float64)
    r2 = np.eye(3, dtype=np.float64)
    p1_tmp = np.zeros((3, 4), dtype=np.float64)
    p2_tmp = np.zeros((3, 4), dtype=np.float64)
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
        P1=p1_tmp,
        P2=p2_tmp,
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

    # Use left pinhole intrinsics for depth and backprojection.
    fx = float(K_PINHOLE_CAM1[0, 0])
    fy = float(K_PINHOLE_CAM1[1, 1])
    cx = float(K_PINHOLE_CAM1[0, 2])
    cy = float(K_PINHOLE_CAM1[1, 2])

    # Return dummy P matrices for compatibility.
    p1 = np.hstack([K_PINHOLE_CAM1, np.zeros((3, 1), dtype=np.float64)])
    p2 = np.hstack([K_PINHOLE_CAM2, np.zeros((3, 1), dtype=np.float64)])
    return (map1x, map1y, map2x, map2y, p1, p2, (fx, fy, cx, cy))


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
            blur = cv2.GaussianBlur(gray_u8, (0, 0), float(HIGHPASS_SIGMA))
            hp = cv2.subtract(gray_u8, blur)
            hp = cv2.add(hp, 128)
            return hp

        m = float(np.mean(gray_u8))
        if not np.isfinite(m) or m < 1e-6:
            return gray_u8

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

    # Robust thresholding: median + k * MAD (less sensitive to moving pixels)
    diff_f = diff_u8.astype(np.float32)
    med = float(np.median(diff_f))
    mad = float(np.median(np.abs(diff_f - med)))
    sigma = 1.4826 * mad
    thr = med + float(AUTO_THRESHOLD_SIGMA) * sigma

    thr *= float(THRESH_SCALE)
    thr = float(np.clip(thr, float(MIN_DIFF_THRESHOLD), float(MAX_DIFF_THRESHOLD)))
    return thr


def _absdiff_illum_compensated(a_u8: np.ndarray, b_u8: np.ndarray) -> np.ndarray:
    if not ILLUM_SHIFT_COMPENSATE:
        return cv2.absdiff(a_u8, b_u8)

    a = a_u8.astype(np.int16)
    b = b_u8.astype(np.int16)
    d = a - b

    if ILLUM_SHIFT_MODE == "row":
        off = np.median(d, axis=1, keepdims=True)
        d = d - off
    elif ILLUM_SHIFT_MODE == "col":
        off = np.median(d, axis=0, keepdims=True)
        d = d - off
    else:
        off = float(np.median(d))
        d = d - off

    d = np.abs(d)
    return np.clip(d, 0, 255).astype(np.uint8)


def _draw_depth_plot(plot_w: int, history: "deque[float]", depth_ema: Optional[float]) -> np.ndarray:
    plot = np.zeros((int(PLOT_HEIGHT_PX), int(plot_w), 3), dtype=np.uint8)
    if plot_w <= 2:
        return plot

    valid = [d for d in history if np.isfinite(d) and d > 0]
    if not valid:
        cv2.putText(
            plot,
            "Z depth history: (no data)",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            2,
            cv2.LINE_AA,
        )
        return plot

    zmin = float(min(valid))
    zmax = float(max(valid))
    if zmax - zmin < 1e-6:
        zmax = zmin + 0.1

    # Pad range for readability
    pad = 0.05 * (zmax - zmin)
    zmin -= pad
    zmax += pad

    h = plot.shape[0]
    n = len(history)
    xs = np.linspace(0, plot_w - 1, num=n, dtype=np.float32)

    pts = []
    for i, z in enumerate(history):
        if not np.isfinite(z) or z <= 0:
            continue
        t = (float(z) - zmin) / (zmax - zmin)
        y = int(round((1.0 - t) * (h - 1)))
        x = int(round(float(xs[i])))
        pts.append((x, y))

    if len(pts) >= 2:
        cv2.polylines(plot, [np.array(pts, dtype=np.int32)], isClosed=False, color=(0, 255, 0), thickness=2)

    # Labels
    cv2.putText(
        plot,
        f"Z depth history (min={zmin:.2f}m max={zmax:.2f}m)",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )
    if depth_ema is not None and np.isfinite(depth_ema):
        cv2.putText(
            plot,
            f"Z_ema={depth_ema:.3f} m",
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return plot


def _motion_mask_from_prev(prev_gray: np.ndarray, gray: np.ndarray) -> Tuple[np.ndarray, float]:
    diff = _absdiff_illum_compensated(gray, prev_gray)
    thr = _robust_threshold_from_diff(diff)
    _, mask = cv2.threshold(diff, int(round(thr)), 255, cv2.THRESH_BINARY)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    return mask, thr


def _motion_mask_from_background(bg_gray_f32: np.ndarray, gray: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
    # NOTE: keep background as float32 for stable EMA updates.
    bg_u8 = cv2.convertScaleAbs(bg_gray_f32)
    diff = _absdiff_illum_compensated(gray, bg_u8)
    thr = _robust_threshold_from_diff(diff)
    _, mask = cv2.threshold(diff, int(round(thr)), 255, cv2.THRESH_BINARY)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    # Update background only where there is NO motion.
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
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    return mask


def _update_background(bg_gray_f32: np.ndarray, gray: np.ndarray, exclude_mask: np.ndarray) -> np.ndarray:
    alpha = float(BG_ALPHA)
    inv = exclude_mask == 0
    if np.any(inv):
        gray_f32 = gray.astype(np.float32)
        bg_gray_f32[inv] = (1.0 - alpha) * bg_gray_f32[inv] + alpha * gray_f32[inv]
    return bg_gray_f32


def _overlay_mask(frame_bgr: np.ndarray, mask_u8: np.ndarray, color_bgr=(0, 0, 255), alpha: float = 0.45) -> np.ndarray:
    if mask_u8 is None or mask_u8.ndim != 2 or not np.any(mask_u8):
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
    # Returns ((cx, cy), area) for the largest connected component.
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


def _triangulate_depth_m(
    u_left: float,
    u_right: float,
    fx: float,
    baseline_m: float,
) -> Optional[float]:
    d = float(u_left - u_right)
    if d <= 0.5:
        return None
    return (fx * baseline_m) / d


def main() -> int:
    cap1, cam1_idx = _open_camera(CAM1_INDICES_TO_TRY, "cam1")
    cap2, cam2_idx = _open_camera(CAM2_INDICES_TO_TRY, "cam2", avoid={int(cam1_idx)})

    prev_l: Optional[np.ndarray] = None
    prev_r: Optional[np.ndarray] = None
    bg_l: Optional[np.ndarray] = None
    bg_r: Optional[np.ndarray] = None

    flicker_l = _FlickerCompensator(target_mean=float(FLICKER_TARGET_MEAN))
    flicker_r = _FlickerCompensator(target_mean=float(FLICKER_TARGET_MEAN))

    frame_id = 0

    depth_hist: "deque[float]" = deque(maxlen=int(PLOT_HISTORY_FRAMES))
    depth_ema: Optional[float] = None

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    rectif_ready = False
    map1x = map1y = map2x = map2y = None
    p1 = p2 = None
    fx = fy = cx = cy = 0.0
    w = h = 0

    try:
        consecutive_fail_cam1 = 0
        consecutive_fail_cam2 = 0
        while True:
            ok1, f1 = cap1.read()
            ok2, f2 = cap2.read()
            if not ok1 or f1 is None:
                consecutive_fail_cam1 += 1
                if consecutive_fail_cam1 >= 30:
                    raise RuntimeError("Failed to read cam1 (too many consecutive failures)")
                cv2.waitKey(1)
                continue
            if not ok2 or f2 is None:
                consecutive_fail_cam2 += 1
                if consecutive_fail_cam2 >= 30:
                    raise RuntimeError("Failed to read cam2 (too many consecutive failures)")
                cv2.waitKey(1)
                continue

            consecutive_fail_cam1 = 0
            consecutive_fail_cam2 = 0

            if f1.shape[:2] != f2.shape[:2] and AUTO_ROTATE_SWAPPED:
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

            if not rectif_ready:
                h, w = f1.shape[:2]
                image_size = (w, h)
                map1x, map1y, map2x, map2y, p1, p2, (fx, fy, cx, cy) = _rectify_maps(image_size)
                rectif_ready = True

            # Rectify into a pinhole model
            left = cv2.remap(f1, map1x, map1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            right = cv2.remap(f2, map2x, map2y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

            gl = _preprocess_gray(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY))
            gr = _preprocess_gray(cv2.cvtColor(right, cv2.COLOR_BGR2GRAY))

            gl = flicker_l.apply(gl)
            gr = flicker_r.apply(gr)

            overlay = np.hstack([left.copy(), right.copy()])

            baseline_m = float(np.linalg.norm(T_12_M.reshape(3)))

            depth_m: Optional[float] = None
            p_cam: Optional[Tuple[float, float, float]] = None

            thr_used: Optional[float] = None

            if USE_RUNNING_BACKGROUND:
                if bg_l is None:
                    bg_l = gl.astype(np.float32)
                if bg_r is None:
                    bg_r = gr.astype(np.float32)

            if USE_RUNNING_BACKGROUND and bg_l is not None and bg_r is not None:
                # Background-diff masks
                mL_bg, thrL, _bg_l_tmp = _motion_mask_from_background(bg_l, gl)
                mR_bg, thrR, _bg_r_tmp = _motion_mask_from_background(bg_r, gr)

                # Frame-to-frame assist masks
                if USE_FRAME_TO_FRAME_ASSIST and prev_l is not None and prev_r is not None:
                    mL_ff = _motion_mask_frame_to_frame(prev_l, gl)
                    mR_ff = _motion_mask_frame_to_frame(prev_r, gr)
                    if MASK_MODE == "combined":
                        mL = cv2.bitwise_or(mL_bg, mL_ff)
                        mR = cv2.bitwise_or(mR_bg, mR_ff)
                    else:
                        mL = mL_ff
                        mR = mR_ff
                else:
                    mL = mL_bg
                    mR = mR_bg

                # Update background, excluding combined motion so foreground won't be absorbed.
                bg_l = _update_background(bg_l, gl, mL)
                bg_r = _update_background(bg_r, gr, mR)

                thr_used = float(max(thrL, thrR))

                # Find blob in left; then search right blob near the same row (epipolar constraint).
                left_blob_stats = _largest_blob_stats(mL)
                track_side_px: Optional[int] = None
                if left_blob_stats is not None:
                    (uL, vL), areaL, (bx, by, bw, bh) = left_blob_stats
                    if TRACK_BOX_FIXED_PX is not None:
                        track_side_px = int(TRACK_BOX_FIXED_PX)
                    else:
                        track_side_px = int(round(float(max(bw, bh)) * float(TRACK_BOX_SCALE)))

                    # Always draw left square when blob exists
                    if DRAW_TRACK_BOX:
                        s = track_side_px if track_side_px is not None else 120
                        x0, y0, x1, y1 = _square_box_from_center(uL, vL, s, w, h)
                        if FILL_TRACK_BOX:
                            left = _overlay_square(left, x0, y0, x1, y1, (0, 255, 255), float(FILL_BOX_ALPHA))
                        cv2.rectangle(left, (x0, y0), (x1, y1), (0, 255, 255), 2)

                    right_blob = _centroid_in_row_band(mR, vL, int(ROW_BAND_PX))

                    # Draw masks as overlays for debugging
                    mL_color = cv2.cvtColor(mL, cv2.COLOR_GRAY2BGR)
                    mR_color = cv2.cvtColor(mR, cv2.COLOR_GRAY2BGR)
                    m_overlay = np.hstack([mL_color, mR_color])

                    if SHOW_MASK_OVERLAY:
                        left_vis = _overlay_mask(left, mL, alpha=float(MASK_OVERLAY_ALPHA))
                        right_vis = _overlay_mask(right, mR, alpha=float(MASK_OVERLAY_ALPHA))
                        overlay = np.hstack([left_vis.copy(), right_vis.copy()])

                    if right_blob is not None:
                        (uR, vR), areaR = right_blob

                        if DRAW_TRACK_BOX:
                            s = track_side_px if track_side_px is not None else 120
                            x0r, y0r, x1r, y1r = _square_box_from_center(uR, vR, s, w, h)
                            if FILL_TRACK_BOX:
                                right = _overlay_square(right, x0r, y0r, x1r, y1r, (0, 255, 255), float(FILL_BOX_ALPHA))
                            cv2.rectangle(right, (x0r, y0r), (x1r, y1r), (0, 255, 255), 2)

                        # Rebuild overlay with updated visuals
                        overlay = np.hstack([left.copy(), right.copy()])

                        # Draw centroids
                        cv2.circle(overlay, (int(round(uL)), int(round(vL))), 6, (0, 255, 0), -1)
                        cv2.circle(overlay, (int(round(uR + w)), int(round(vR))), 6, (0, 255, 0), -1)


                        depth_m = _triangulate_depth_m(uL, uR, fx=fx, baseline_m=baseline_m)
                        if depth_m is not None:
                            if depth_ema is None:
                                depth_ema = float(depth_m)
                            else:
                                a = float(DEPTH_EMA_ALPHA)
                                depth_ema = (1.0 - a) * float(depth_ema) + a * float(depth_m)

                            # Compute a 3D point in left rectified camera coordinates.
                            x = (uL - cx) / fx
                            y = (vL - cy) / fy
                            X = x * depth_m
                            Y = y * depth_m
                            Z = depth_m
                            p_cam = (X, Y, Z)

                        # Show debug masks below
                        overlay = np.vstack([overlay, m_overlay])
                    else:
                        overlay = np.vstack([overlay, m_overlay])

            elif (not USE_RUNNING_BACKGROUND) and prev_l is not None and prev_r is not None:
                mL, thrL = _motion_mask_from_prev(prev_l, gl)
                mR, thrR = _motion_mask_from_prev(prev_r, gr)
                thr_used = float(max(thrL, thrR))

                # Find blob in left; then search right blob near the same row (epipolar constraint).
                left_blob = _largest_blob_centroid(mL)
                if left_blob is not None:
                    (uL, vL), areaL = left_blob
                    right_blob = _centroid_in_row_band(mR, vL, int(ROW_BAND_PX))

                    # Draw masks as overlays for debugging
                    mL_color = cv2.cvtColor(mL, cv2.COLOR_GRAY2BGR)
                    mR_color = cv2.cvtColor(mR, cv2.COLOR_GRAY2BGR)
                    m_overlay = np.hstack([mL_color, mR_color])

                    if right_blob is not None:
                        (uR, vR), areaR = right_blob

                        # Draw centroids
                        cv2.circle(overlay, (int(round(uL)), int(round(vL))), 6, (0, 255, 0), -1)
                        cv2.circle(overlay, (int(round(uR + w)), int(round(vR))), 6, (0, 255, 0), -1)

                        depth_m = _triangulate_depth_m(uL, uR, fx=fx, baseline_m=baseline_m)
                        if depth_m is not None:
                            # Compute a 3D point in left rectified camera coordinates.
                            x = (uL - cx) / fx
                            y = (vL - cy) / fy
                            X = x * depth_m
                            Y = y * depth_m
                            Z = depth_m
                            p_cam = (X, Y, Z)

                        # Show debug masks below
                        overlay = np.vstack([overlay, m_overlay])
                    else:
                        overlay = np.vstack([overlay, m_overlay])

            # UI text
            cv2.putText(
                overlay,
                (
                    f"Baseline: {baseline_m:.3f} m | fx(rect): {fx:.1f} px | "
                    f"thr={thr_used:.1f}" if thr_used is not None else f"Baseline: {baseline_m:.3f} m | fx(rect): {fx:.1f} px"
                ),
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

            if depth_m is not None:
                cv2.putText(
                    overlay,
                    f"Depth: {depth_m:.3f} m",
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                if p_cam is not None:
                    X, Y, Z = p_cam
                    cv2.putText(
                        overlay,
                        f"Point (cam1 rect) [m]: X={X:+.3f} Y={Y:+.3f} Z={Z:+.3f}",
                        (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
            else:
                cv2.putText(
                    overlay,
                    "Depth: --- (need motion in both views)",
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.putText(
                overlay,
                "q=quit  r=reset background",
                (10, overlay.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            # Update depth history + add plot strip
            depth_hist.append(float(depth_m) if depth_m is not None else float("nan"))
            plot = _draw_depth_plot(overlay.shape[1], depth_hist, depth_ema)
            overlay = np.vstack([overlay, plot])

            cv2.imshow(WINDOW_NAME, overlay)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                prev_l = None
                prev_r = None
                bg_l = None
                bg_r = None
                depth_hist.clear()
                depth_ema = None
                flicker_l = _FlickerCompensator(target_mean=float(FLICKER_TARGET_MEAN))
                flicker_r = _FlickerCompensator(target_mean=float(FLICKER_TARGET_MEAN))
                print("Reset background frames.")

            # Update previous
            prev_l = gl
            prev_r = gr

            # Optional: save debug snapshots
            if SAVE_DEBUG_FRAMES and (frame_id % 60 == 0):
                _ensure_dir(DEBUG_DIR)
                cv2.imwrite(str(DEBUG_DIR / f"frame_{frame_id:06d}_overlay.png"), overlay)

            frame_id += 1

    finally:
        cap1.release()
        cap2.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
