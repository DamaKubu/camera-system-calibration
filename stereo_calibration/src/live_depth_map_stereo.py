"""live_depth_map_stereo.py

Live stereo depth map (disparity + metric depth) using OpenCV only.

You asked to assume the same intrinsics for both cameras:
  K_fisheye = [[438.79959461, 0, 265.11808265],
              [0, 440.11111308, 328.91404463],
              [0, 0, 1]]
  D_fisheye = [-0.07965557, 0.02192719, -0.09424158, 0.08575581]
  K_new (virtual pinhole) = [[382.75119497, 0, 239.5],
                             [0, 383.8951916, 319.5],
                             [0, 0, 1]]
Baseline is assumed to be 0.98 m.

Critical note
- A metric depth map requires rectified images AND a metric baseline.
- Rectification normally needs stereo extrinsics (R, T). Since your
  cv2.fisheye.stereoCalibrate is failing on your OpenCV build, this script
  estimates R,T from a few chessboard pairs using per-camera PnP:
    1) Undistort detected corners into the K_new pinhole model.
    2) SolvePnP for each camera separately (object->cam pose).
    3) Derive cam1->cam2 transform per frame, then average across frames.

Controls
- c : capture a pose pair (needs chessboard detected in BOTH cameras)
- g : compute/refresh extrinsics from captured pairs
- q : quit

Once extrinsics are available, the script shows:
- Rectified left/right
- Disparity (StereoSGBM)
- Depth in meters: depth = fx * baseline / disparity

Compatibility
- Python 3.9+
- OpenCV >= 4.5
- NumPy only
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


# =========================
# User settings
# =========================

# Cameras
CAM1_INDICES_TO_TRY = [2, 0]
CAM2_INDICES_TO_TRY = [3, 1]

CAPTURE_WIDTH: Optional[int] = None
CAPTURE_HEIGHT: Optional[int] = None

# Chessboard (inner corners)
CHESSBOARD_INNER_CORNERS_X = 8
CHESSBOARD_INNER_CORNERS_Y = 5
CHESSBOARD_SQUARE_SIZE_M = 0.030

# Intrinsics (assumed identical for both cameras)
K_FISHEYE = np.array(
    [[438.79959461, 0.0, 265.11808265], [0.0, 440.11111308, 328.91404463], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
D_FISHEYE = np.array([[-0.07965557], [0.02192719], [-0.09424158], [0.08575581]], dtype=np.float64)

# Virtual pinhole model to undistort points for solvePnP
K_NEW = np.array(
    [[382.75119497, 0.0, 239.5], [0.0, 383.8951916, 319.5], [0.0, 0.0, 1.0]], dtype=np.float64
)

BASELINE_M = 0.98

# How many pose pairs to capture before computing extrinsics
MIN_POSE_PAIRS = 10

# StereoSGBM parameters (tune if needed)
SGBM_MIN_DISPARITY = 0
SGBM_NUM_DISPARITIES = 16 * 10  # must be multiple of 16
SGBM_BLOCK_SIZE = 7  # odd
SGBM_P1 = 8 * 1 * SGBM_BLOCK_SIZE * SGBM_BLOCK_SIZE
SGBM_P2 = 32 * 1 * SGBM_BLOCK_SIZE * SGBM_BLOCK_SIZE
SGBM_UNIQUENESS_RATIO = 10
SGBM_SPECKLE_WINDOW_SIZE = 100
SGBM_SPECKLE_RANGE = 2
SGBM_DISP12_MAX_DIFF = 1

# Depth visualization range
DEPTH_MAX_M = 10.0

# Saving captured images (so your captures persist on disk)
SAVE_CAPTURED_IMAGES = True
CAPTURE_IMAGE_DIR = Path("calibration_output") / "depth_captures"

WINDOW_NAME = "Live Stereo Depth (capture c, compute g, quit q)"


# =========================
# Data structures
# =========================


@dataclass
class PosePair:
    rvec1: np.ndarray
    tvec1: np.ndarray
    rvec2: np.ndarray
    tvec2: np.ndarray


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _timestamp_tag() -> str:
    # filesystem-friendly UTC tag
    return cv2.getTickCount().__str__()


def _save_capture_images(
    capture_index: int,
    frame1_bgr: np.ndarray,
    frame2_bgr: np.ndarray,
    left_rect_bgr: Optional[np.ndarray] = None,
    right_rect_bgr: Optional[np.ndarray] = None,
    disp_vis_bgr: Optional[np.ndarray] = None,
    depth_vis_bgr: Optional[np.ndarray] = None,
) -> None:
    if not SAVE_CAPTURED_IMAGES:
        return

    _ensure_dir(CAPTURE_IMAGE_DIR)
    tag = _timestamp_tag()
    prefix = f"cap_{capture_index:04d}_{tag}"

    p_l = CAPTURE_IMAGE_DIR / f"{prefix}_left_raw.png"
    p_r = CAPTURE_IMAGE_DIR / f"{prefix}_right_raw.png"
    cv2.imwrite(str(p_l), frame1_bgr)
    cv2.imwrite(str(p_r), frame2_bgr)

    if left_rect_bgr is not None and right_rect_bgr is not None:
        cv2.imwrite(str(CAPTURE_IMAGE_DIR / f"{prefix}_left_rect.png"), left_rect_bgr)
        cv2.imwrite(str(CAPTURE_IMAGE_DIR / f"{prefix}_right_rect.png"), right_rect_bgr)
    if disp_vis_bgr is not None:
        cv2.imwrite(str(CAPTURE_IMAGE_DIR / f"{prefix}_disparity_vis.png"), disp_vis_bgr)
    if depth_vis_bgr is not None:
        cv2.imwrite(str(CAPTURE_IMAGE_DIR / f"{prefix}_depth_vis.png"), depth_vis_bgr)


# =========================
# Helpers
# =========================


def _open_camera(indices: Sequence[int], label: str) -> cv2.VideoCapture:
    last_error: Optional[str] = None
    cap: Optional[cv2.VideoCapture] = None

    for idx in indices:
        cap = cv2.VideoCapture(int(idx))
        if cap.isOpened():
            print(f"Using {label} camera index: {int(idx)}")
            break
        last_error = f"Tried {label} camera index {int(idx)} but could not open it."
        cap.release()
        cap = None

    if cap is None or not cap.isOpened():
        raise RuntimeError((last_error or f"Could not open {label} camera.") + " Check permissions.")

    if CAPTURE_WIDTH is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(CAPTURE_WIDTH))
    if CAPTURE_HEIGHT is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(CAPTURE_HEIGHT))

    return cap


def _chessboard_object_points() -> np.ndarray:
    pattern = (int(CHESSBOARD_INNER_CORNERS_X), int(CHESSBOARD_INNER_CORNERS_Y))
    objp = np.zeros((pattern[0] * pattern[1], 3), dtype=np.float64)
    grid_x, grid_y = np.meshgrid(np.arange(pattern[0], dtype=np.float64), np.arange(pattern[1], dtype=np.float64))
    objp[:, 0] = grid_x.reshape(-1) * float(CHESSBOARD_SQUARE_SIZE_M)
    objp[:, 1] = grid_y.reshape(-1) * float(CHESSBOARD_SQUARE_SIZE_M)
    return objp.reshape(-1, 1, 3)


def _detect_chessboard(gray: np.ndarray, pattern: Tuple[int, int]) -> Tuple[bool, Optional[np.ndarray]]:
    ok, corners = cv2.findChessboardCorners(
        gray,
        pattern,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK,
    )
    if not ok or corners is None:
        return False, None

    cv2.cornerSubPix(
        gray,
        corners,
        winSize=(11, 11),
        zeroZone=(-1, -1),
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4),
    )
    return True, corners


def _undistort_points_to_pinhole(corners_px: np.ndarray) -> np.ndarray:
    # Convert fisheye-distorted pixel points into pixel points under K_NEW.
    # Output shape: (N,1,2)
    und = cv2.fisheye.undistortPoints(
        corners_px.astype(np.float64),
        K_FISHEYE,
        D_FISHEYE,
        R=np.eye(3, dtype=np.float64),
        P=K_NEW,
    )
    return und


def _solve_pnp(objp: np.ndarray, corners_px: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    und = _undistort_points_to_pinhole(corners_px)

    # We now have points in the undistorted pinhole pixel coordinate system (K_NEW).
    ok, rvec, tvec = cv2.solvePnP(
        objectPoints=objp,
        imagePoints=und,
        cameraMatrix=K_NEW,
        distCoeffs=None,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        raise RuntimeError("solvePnP failed")
    return rvec.astype(np.float64), tvec.astype(np.float64)


def _rt_to_matrix(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rmat, _ = cv2.Rodrigues(rvec)
    tvec = tvec.reshape(3, 1)
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rmat
    t[:3, 3:] = tvec
    return t


def _average_rotation(rot_mats: List[np.ndarray]) -> np.ndarray:
    # Average rotations by projecting the sum onto SO(3) (SVD).
    m = np.zeros((3, 3), dtype=np.float64)
    for r in rot_mats:
        m += r
    u, _s, vt = np.linalg.svd(m)
    r_avg = u @ vt
    if np.linalg.det(r_avg) < 0:
        u[:, -1] *= -1
        r_avg = u @ vt
    return r_avg


def _estimate_stereo_extrinsics(pose_pairs: List[PosePair]) -> Tuple[np.ndarray, np.ndarray]:
    # Each pose is object->cam. Let T_c_o be transform from object to camera.
    # Then cam1->cam2 is:
    #   T_c2_c1 = T_c2_o * inv(T_c1_o)
    t_list: List[np.ndarray] = []
    r_list: List[np.ndarray] = []

    for pp in pose_pairs:
        t_c1_o = _rt_to_matrix(pp.rvec1, pp.tvec1)
        t_c2_o = _rt_to_matrix(pp.rvec2, pp.tvec2)
        t_c2_c1 = t_c2_o @ np.linalg.inv(t_c1_o)

        r_list.append(t_c2_c1[:3, :3])
        t_list.append(t_c2_c1[:3, 3].reshape(3, 1))

    r = _average_rotation(r_list)
    t = np.mean(np.stack(t_list, axis=0), axis=0).reshape(3, 1)

    # Enforce the known baseline magnitude to stabilize metric depth.
    baseline_est = float(np.linalg.norm(t.reshape(3)))
    if baseline_est > 1e-9:
        scale = float(BASELINE_M) / baseline_est
        t *= scale

    return r, t


def _build_rectification_maps(
    image_size: Tuple[int, int], r: np.ndarray, t: np.ndarray
) -> Tuple[Tuple[int, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    # Use fisheye stereoRectify to get a pinhole rectified projection.
    w, h = image_size

    r1 = np.eye(3, dtype=np.float64)
    r2 = np.eye(3, dtype=np.float64)
    p1 = np.zeros((3, 4), dtype=np.float64)
    p2 = np.zeros((3, 4), dtype=np.float64)
    q = np.zeros((4, 4), dtype=np.float64)

    cv2.fisheye.stereoRectify(
        K1=K_FISHEYE,
        D1=D_FISHEYE,
        K2=K_FISHEYE,
        D2=D_FISHEYE,
        imageSize=image_size,
        R=r,
        tvec=t,
        R1=r1,
        R2=r2,
        P1=p1,
        P2=p2,
        Q=q,
        flags=cv2.CALIB_ZERO_DISPARITY,
        newImageSize=image_size,
        balance=0.0,
        fov_scale=1.0,
    )

    map1x, map1y = cv2.fisheye.initUndistortRectifyMap(
        K=K_FISHEYE,
        D=D_FISHEYE,
        R=r1,
        P=p1[:, :3],
        size=image_size,
        m1type=cv2.CV_16SC2,
    )
    map2x, map2y = cv2.fisheye.initUndistortRectifyMap(
        K=K_FISHEYE,
        D=D_FISHEYE,
        R=r2,
        P=p2[:, :3],
        size=image_size,
        m1type=cv2.CV_16SC2,
    )

    fx = float(p1[0, 0])
    if fx <= 0:
        raise RuntimeError("Invalid rectified fx")

    return image_size, map1x, map1y, map2x, map2y, fx


def main() -> int:
    if float(BASELINE_M) <= 0:
        raise ValueError("BASELINE_M must be > 0")

    cap1 = _open_camera(CAM1_INDICES_TO_TRY, "cam1")
    cap2 = _open_camera(CAM2_INDICES_TO_TRY, "cam2")

    pattern = (int(CHESSBOARD_INNER_CORNERS_X), int(CHESSBOARD_INNER_CORNERS_Y))
    objp = _chessboard_object_points()

    pose_pairs: List[PosePair] = []

    rect_ready = False
    maps = None
    fx_rect = None

    stereo = cv2.StereoSGBM_create(
        minDisparity=int(SGBM_MIN_DISPARITY),
        numDisparities=int(SGBM_NUM_DISPARITIES),
        blockSize=int(SGBM_BLOCK_SIZE),
        P1=int(SGBM_P1),
        P2=int(SGBM_P2),
        uniquenessRatio=int(SGBM_UNIQUENESS_RATIO),
        speckleWindowSize=int(SGBM_SPECKLE_WINDOW_SIZE),
        speckleRange=int(SGBM_SPECKLE_RANGE),
        disp12MaxDiff=int(SGBM_DISP12_MAX_DIFF),
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    # Mouse capture support (left or right click) == pressing 'c'.
    capture_requested_by_mouse = {"flag": False}

    def _on_mouse(event: int, _x: int, _y: int, _flags: int, _param) -> None:
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            capture_requested_by_mouse["flag"] = True

    cv2.setMouseCallback(WINDOW_NAME, _on_mouse)

    try:
        # Keep the latest computed visualizations so a capture can save them.
        last_left_rect: Optional[np.ndarray] = None
        last_right_rect: Optional[np.ndarray] = None
        last_disp_vis: Optional[np.ndarray] = None
        last_depth_vis: Optional[np.ndarray] = None

        while True:
            ok1, frame1 = cap1.read()
            ok2, frame2 = cap2.read()
            if not ok1 or frame1 is None:
                raise RuntimeError("Failed to read cam1")
            if not ok2 or frame2 is None:
                raise RuntimeError("Failed to read cam2")

            if frame1.shape[:2] != frame2.shape[:2]:
                raise RuntimeError(f"Resolution mismatch: cam1={frame1.shape[:2]} cam2={frame2.shape[:2]}")

            h, w = frame1.shape[:2]
            image_size = (w, h)

            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

            vis1 = frame1.copy()
            vis2 = frame2.copy()

            ok_cb1, corners1 = _detect_chessboard(gray1, pattern)
            ok_cb2, corners2 = _detect_chessboard(gray2, pattern)

            if ok_cb1 and corners1 is not None:
                cv2.drawChessboardCorners(vis1, pattern, corners1, ok_cb1)
            if ok_cb2 and corners2 is not None:
                cv2.drawChessboardCorners(vis2, pattern, corners2, ok_cb2)

            stacked = np.hstack([vis1, vis2])

            status = f"poses: {len(pose_pairs)}/{MIN_POSE_PAIRS} | rect: {'yes' if rect_ready else 'no'}"
            cv2.putText(stacked, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(
                stacked,
                "c or mouse click=capture  g=compute extrinsics  q=quit",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

            if rect_ready and maps is not None and fx_rect is not None:
                map1x, map1y, map2x, map2y = maps

                left_rect = cv2.remap(frame1, map1x, map1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                right_rect = cv2.remap(frame2, map2x, map2y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

                gl = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
                gr = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)

                disp = stereo.compute(gl, gr).astype(np.float32) / 16.0

                # Depth in meters. Avoid divide-by-zero and invalid disparity.
                with np.errstate(divide="ignore"):
                    depth = (float(fx_rect) * float(BASELINE_M)) / disp

                depth[disp <= 0.0] = 0.0
                depth[~np.isfinite(depth)] = 0.0

                # Visualize depth as colormap
                depth_vis = np.clip(depth, 0.0, float(DEPTH_MAX_M))
                depth_vis = (depth_vis / float(DEPTH_MAX_M) * 255.0).astype(np.uint8)
                depth_vis = cv2.applyColorMap(255 - depth_vis, cv2.COLORMAP_TURBO)

                disp_vis = np.clip(disp, 0.0, float(SGBM_NUM_DISPARITIES)).astype(np.float32)
                disp_vis = (disp_vis / float(SGBM_NUM_DISPARITIES) * 255.0).astype(np.uint8)
                disp_vis = cv2.applyColorMap(disp_vis, cv2.COLORMAP_TURBO)

                # Store latest snapshots for saving.
                last_left_rect = left_rect
                last_right_rect = right_rect
                last_disp_vis = disp_vis
                last_depth_vis = depth_vis

                top = np.hstack([
                    cv2.resize(left_rect, (w, h)),
                    cv2.resize(right_rect, (w, h)),
                ])
                bottom = np.hstack([
                    cv2.resize(disp_vis, (w, h)),
                    cv2.resize(depth_vis, (w, h)),
                ])
                stacked = np.vstack([top, bottom])

                cv2.putText(stacked, "Rectified L | Rectified R", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(stacked, "Disparity | Depth (m)", (10, h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow(WINDOW_NAME, stacked)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            capture_now = (key == ord("c")) or capture_requested_by_mouse["flag"]
            if capture_now:
                capture_requested_by_mouse["flag"] = False
                if not ok_cb1 or corners1 is None or not ok_cb2 or corners2 is None:
                    print("Rejected: chessboard must be detected in BOTH views")
                    continue

                try:
                    rvec1, tvec1 = _solve_pnp(objp, corners1)
                    rvec2, tvec2 = _solve_pnp(objp, corners2)
                except Exception as exc:
                    print(f"Rejected: solvePnP failed: {exc}")
                    continue

                pose_pairs.append(PosePair(rvec1=rvec1, tvec1=tvec1, rvec2=rvec2, tvec2=tvec2))
                print(f"Captured pose pair: {len(pose_pairs)}")

                # Save images immediately so captures never vanish.
                try:
                    _save_capture_images(
                        capture_index=len(pose_pairs),
                        frame1_bgr=frame1,
                        frame2_bgr=frame2,
                        left_rect_bgr=last_left_rect,
                        right_rect_bgr=last_right_rect,
                        disp_vis_bgr=last_disp_vis,
                        depth_vis_bgr=last_depth_vis,
                    )
                    if SAVE_CAPTURED_IMAGES:
                        print(f"Saved capture images to: {CAPTURE_IMAGE_DIR}")
                except Exception as exc:
                    print(f"Warning: failed to save capture images: {exc}")

            if key == ord("g"):
                if len(pose_pairs) < MIN_POSE_PAIRS:
                    print(f"Need at least {MIN_POSE_PAIRS} pose pairs; have {len(pose_pairs)}")
                    continue

                r, t = _estimate_stereo_extrinsics(pose_pairs)
                baseline_est = float(np.linalg.norm(t.reshape(3)))
                print("Estimated R (cam1->cam2):\n", r)
                print("Estimated T (cam1->cam2) [m]:\n", t.reshape(-1))
                print(f"Baseline enforced/estimated: {baseline_est:.4f} m")

                _size, map1x, map1y, map2x, map2y, fx = _build_rectification_maps(image_size, r, t)
                maps = (map1x, map1y, map2x, map2y)
                fx_rect = fx
                rect_ready = True

    finally:
        cap1.release()
        cap2.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
