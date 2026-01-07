"""tri_camera_relative_pose.py

Estimate relative poses of 3 fixed cameras using a moving calibration target.

- Opens 3 cameras simultaneously (best-effort sync via grab/retrieve).
- Detects an ArUco GridBoard (preferred) OR a chessboard.
- For each camera, estimates target pose (board->camera) via solvePnP (or aruco.estimatePoseBoard).
- Uses camera 0 as the world frame, computes camera1 and camera2 poses w.r.t camera0.
- Accumulates many observations and averages rotations/translations for robustness.

Dependencies: OpenCV, NumPy, stdlib.

Notes:
- For ArUco support you likely need: opencv-contrib-python.
- Supports both pinhole and fisheye intrinsics; fisheye uses undistorted points with optional K_new.

Example:
  python stereo_calibration/src/tri_camera_relative_pose.py \
    --cam0 0 --cam1 1 --cam2 2 \
    --calib0 cam0.yaml --calib1 cam1.yaml --calib2 cam2.yaml \
    --target aruco --dict DICT_4X4_50 --grid 5 7 --marker-len 0.03 --marker-sep 0.006

  python stereo_calibration/src/tri_camera_relative_pose.py \
    --cam0 0 --cam1 1 --cam2 2 \
    --calib0 cam0.yaml --calib1 cam1.yaml --calib2 cam2.yaml \
        --target chess --chess 9 6 --square 0.065

Controls:
- q: quit (prints final averaged poses, saves JSON if --out)
- r: reset accumulation
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# -------------------------
# Calibration loading
# -------------------------


@dataclass
class CameraCalib:
    model: str  # 'pinhole' or 'fisheye'
    K: np.ndarray  # (3,3)
    D: np.ndarray  # (N,1) or (1,N)
    size: Optional[Tuple[int, int]] = None  # (w,h)
    K_new: Optional[np.ndarray] = None  # (3,3) for fisheye->pinhole workflows


def _scale_intrinsics(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64).copy()
    K[0, 0] *= float(sx)
    K[1, 1] *= float(sy)
    K[0, 2] *= float(sx)
    K[1, 2] *= float(sy)
    return K


def _maybe_scale_calib_to_frame(calib: CameraCalib, frame_bgr: np.ndarray, label: str) -> CameraCalib:
    """Scale K (and K_new) from stored calib.size to the actual captured frame size.

    If calib.size is missing, returns the calib unchanged.
    """

    if calib.size is None:
        return calib

    h, w = frame_bgr.shape[:2]
    cw, ch = int(calib.size[0]), int(calib.size[1])
    if cw <= 0 or ch <= 0:
        return calib
    if (w, h) == (cw, ch):
        return calib

    sx = float(w) / float(cw)
    sy = float(h) / float(ch)

    K_scaled = _scale_intrinsics(calib.K, sx, sy)
    Knew_scaled = None
    if calib.K_new is not None:
        Knew_scaled = _scale_intrinsics(calib.K_new, sx, sy)

    print(f"[calib] {label}: capture={w}x{h} calib={cw}x{ch} scale=({sx:.4f},{sy:.4f})")
    return CameraCalib(model=calib.model, K=K_scaled, D=calib.D, size=(w, h), K_new=Knew_scaled)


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


def _fs_read_int_pair(fs: cv2.FileStorage, key: str) -> Optional[Tuple[int, int]]:
    node = fs.getNode(key)
    if node.empty():
        return None
    m = node.mat()
    if m is None or m.size == 0:
        return None
    arr = np.array(m).reshape(-1)
    if arr.size < 2:
        return None
    return int(arr[0]), int(arr[1])


def load_calibration_yaml(path: Path) -> CameraCalib:
    if not path.exists():
        raise FileNotFoundError(path)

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
            D = np.zeros((4, 1), dtype=np.float64)

        size = None
        wh = _fs_read_int_pair(fs, "image_size")
        if wh is not None:
            size = (int(wh[0]), int(wh[1]))
        else:
            w = _fs_read_mat(fs, "image_width")
            h = _fs_read_mat(fs, "image_height")
            if w is not None and h is not None:
                size = (int(np.array(w).reshape(-1)[0]), int(np.array(h).reshape(-1)[0]))

        K_new = _fs_read_mat(fs, "K_new", "Knew", "new_camera_matrix", "newCameraMatrix")
        if K_new is not None:
            K_new = np.array(K_new, dtype=np.float64)

        return CameraCalib(model=model, K=np.array(K, dtype=np.float64), D=np.array(D, dtype=np.float64), size=size, K_new=K_new)
    finally:
        fs.release()


# -------------------------
# Math helpers
# -------------------------


def _rt_to_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t.reshape(3)
    return T


def _invert_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=np.float64)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def _R_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    # Robust-ish conversion (w,x,y,z)
    R = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    else:
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s

    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _quat_to_R(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q_wxyz]
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    return R


def average_rotations(rotations: Sequence[np.ndarray]) -> np.ndarray:
    # Simple quaternion mean with sign alignment
    if not rotations:
        return np.eye(3, dtype=np.float64)

    qs: List[np.ndarray] = []
    for R in rotations:
        qs.append(_R_to_quat_wxyz(R))

    q0 = qs[0]
    for i in range(len(qs)):
        if float(np.dot(q0, qs[i])) < 0.0:
            qs[i] = -qs[i]

    q_mean = np.mean(np.stack(qs, axis=0), axis=0)
    n = float(np.linalg.norm(q_mean))
    if n < 1e-12:
        return rotations[0]
    q_mean /= n
    return _quat_to_R(q_mean)


# -------------------------
# Target detection + pose
# -------------------------


def _undistort_points_for_pose(
    pts_px: np.ndarray, calib: CameraCalib
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (undistorted_pixel_points Nx2, K_used, dist_used).

    For pinhole: returns original points + (K, D).
    For fisheye: undistorts to pixel coordinates using P=K_new (or K).
    """

    if calib.model.startswith("fish"):
        Kp = calib.K_new if calib.K_new is not None else calib.K
        pts = np.asarray(pts_px, dtype=np.float64).reshape(-1, 1, 2)
        und = cv2.fisheye.undistortPoints(pts, calib.K, calib.D, R=np.eye(3), P=Kp)
        und = und.reshape(-1, 2)
        return und, Kp, np.zeros((4, 1), dtype=np.float64)

    return np.asarray(pts_px, dtype=np.float64).reshape(-1, 2), calib.K, calib.D


def estimate_pose_aruco(
    gray: np.ndarray,
    calib: CameraCalib,
    dictionary_name: str,
    grid: Tuple[int, int],
    marker_len_m: float,
    marker_sep_m: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("cv2.aruco not available. Install opencv-contrib-python.")

    dict_id = getattr(cv2.aruco, dictionary_name, None)
    if dict_id is None:
        raise ValueError(f"Unknown dictionary: {dictionary_name}")

    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.GridBoard(grid, float(marker_len_m), float(marker_sep_m), aruco_dict)

    corners, ids, rejected = cv2.aruco.detectMarkers(gray, aruco_dict)
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if ids is None or len(ids) == 0:
        return None, None, vis

    cv2.aruco.drawDetectedMarkers(vis, corners, ids)

    # For fisheye, undistort each marker corner set to pinhole pixel coordinates
    if calib.model.startswith("fish"):
        Kp = calib.K_new if calib.K_new is not None else calib.K
        corners_u = []
        for c in corners:
            c = np.asarray(c, dtype=np.float64).reshape(-1, 2)
            und, _, _ = _undistort_points_for_pose(c, calib)
            corners_u.append(und.reshape(1, -1, 2).astype(np.float32))
        dist = np.zeros((4, 1), dtype=np.float64)
        ok, rvec, tvec = cv2.aruco.estimatePoseBoard(corners_u, ids, board, Kp, dist, None, None)
    else:
        ok, rvec, tvec = cv2.aruco.estimatePoseBoard(corners, ids, board, calib.K, calib.D, None, None)

    if ok <= 0 or rvec is None or tvec is None:
        return None, None, vis

    # Draw axes on the visualization
    K_draw = calib.K_new if (calib.model.startswith("fish") and calib.K_new is not None) else calib.K
    D_draw = np.zeros((4, 1), dtype=np.float64) if calib.model.startswith("fish") else calib.D
    cv2.drawFrameAxes(vis, K_draw, D_draw, rvec, tvec, float(marker_len_m) * 2.0)

    return rvec.reshape(3, 1).astype(np.float64), tvec.reshape(3, 1).astype(np.float64), vis


def estimate_pose_chessboard(
    gray: np.ndarray,
    calib: CameraCalib,
    chess: Tuple[int, int],
    square_m: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    cols, rows = int(chess[0]), int(chess[1])

    # Object points in board coordinates
    objp = np.zeros((rows * cols, 3), np.float64)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_m)

    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    ok, corners = cv2.findChessboardCorners(gray, (cols, rows))
    if not ok or corners is None:
        return None, None, vis

    corners2 = cv2.cornerSubPix(
        gray,
        corners,
        winSize=(11, 11),
        zeroZone=(-1, -1),
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
    )

    cv2.drawChessboardCorners(vis, (cols, rows), corners2, ok)

    pts_px = corners2.reshape(-1, 2)
    und, K_used, D_used = _undistort_points_for_pose(pts_px, calib)

    ok2, rvec, tvec = cv2.solvePnP(objp, und.reshape(-1, 1, 2), K_used, D_used, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok2:
        return None, None, vis

    cv2.drawFrameAxes(vis, K_used, D_used, rvec, tvec, float(square_m) * 3.0)
    return np.asarray(rvec, dtype=np.float64).reshape(3, 1), np.asarray(tvec, dtype=np.float64).reshape(3, 1), vis


# -------------------------
# Capture helpers
# -------------------------


CAMERA_BACKENDS: "tuple[int, ...]" = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)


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

        # Warmup
        for _ in range(5):
            cap.grab()

        return cap

    raise RuntimeError(last_err or f"Failed to open {label}")


def _read_synced_3(cap0: cv2.VideoCapture, cap1: cv2.VideoCapture, cap2: cv2.VideoCapture) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    # Best-effort sync: grab all, retrieve all
    ok0 = cap0.grab()
    ok1 = cap1.grab()
    ok2 = cap2.grab()
    t = time.time()
    if not (ok0 and ok1 and ok2):
        raise RuntimeError("grab failed")

    ok0, f0 = cap0.retrieve()
    ok1, f1 = cap1.retrieve()
    ok2, f2 = cap2.retrieve()
    if not (ok0 and ok1 and ok2) or f0 is None or f1 is None or f2 is None:
        raise RuntimeError("retrieve failed")

    return f0, f1, f2, t


def _read_3_unsynced(cap0: cv2.VideoCapture, cap1: cv2.VideoCapture, cap2: cv2.VideoCapture) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    ok0, f0 = cap0.read()
    ok1, f1 = cap1.read()
    ok2, f2 = cap2.read()
    t = time.time()
    if not (ok0 and ok1 and ok2) or f0 is None or f1 is None or f2 is None:
        raise RuntimeError(f"read failed ok0={ok0} ok1={ok1} ok2={ok2}")
    return f0, f1, f2, t


def _make_placeholder(w: int, h: int, lines: Sequence[str]) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    y = 30
    for s in lines:
        cv2.putText(img, str(s), (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        y += 28
    return img


# -------------------------
# Main loop
# -------------------------


def _rvec_tvec_to_Rt(rvec: np.ndarray, tvec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    t = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    return R, t


def _relative_cam_pose_from_board(
    rvec0: np.ndarray,
    tvec0: np.ndarray,
    rvec1: np.ndarray,
    tvec1: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (R_01, t_01) mapping cam1 coords into cam0 coords.

    Given board->cam transforms for camera0 and camera1.
    """

    R0, t0 = _rvec_tvec_to_Rt(rvec0, tvec0)
    R1, t1 = _rvec_tvec_to_Rt(rvec1, tvec1)

    R01 = R0 @ R1.T
    t01 = t0 - R01 @ t1
    return R01, t01


def main() -> int:
    ap = argparse.ArgumentParser()

    ap.add_argument("--cam0", type=int, required=True)
    ap.add_argument("--cam1", type=int, required=True)
    ap.add_argument("--cam2", type=int, required=True)

    ap.add_argument("--calib0", type=Path, required=True)
    ap.add_argument("--calib1", type=Path, required=True)
    ap.add_argument("--calib2", type=Path, required=True)

    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)

    ap.add_argument("--target", choices=["aruco", "chess"], default="aruco")

    # ArUco
    ap.add_argument("--dict", dest="dict_name", default="DICT_4X4_50")
    ap.add_argument("--grid", nargs=2, type=int, metavar=("MARKERS_X", "MARKERS_Y"), default=(5, 7))
    ap.add_argument("--marker-len", type=float, default=0.03)
    ap.add_argument("--marker-sep", type=float, default=0.006)

    # Chessboard
    ap.add_argument("--chess", nargs=2, type=int, metavar=("COLS", "ROWS"), default=(9, 6))
    ap.add_argument("--square", type=float, default=0.065, help="Chessboard square size in meters")

    ap.add_argument("--min-obs", type=int, default=25, help="Minimum observations before reporting stable output")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output file")
    ap.add_argument(
        "--no-sync",
        action="store_true",
        help="Don't try best-effort sync via grab/retrieve; use cap.read() for each camera.",
    )

    args = ap.parse_args()

    calib0 = load_calibration_yaml(args.calib0)
    calib1 = load_calibration_yaml(args.calib1)
    calib2 = load_calibration_yaml(args.calib2)

    cap0 = _open_camera(args.cam0, "cam0", args.width, args.height)
    cap1 = _open_camera(args.cam1, "cam1", args.width, args.height)
    cap2 = _open_camera(args.cam2, "cam2", args.width, args.height)

    # Create windows early so you always see something.
    for name in ("cam0", "cam1", "cam2"):
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)

    try:
        rots_01: List[np.ndarray] = []
        ts_01: List[np.ndarray] = []
        rots_02: List[np.ndarray] = []
        ts_02: List[np.ndarray] = []

        calib_scaled = False

        read_failures = 0
        last_err_print = 0.0
        last_frame_shape: Optional[Tuple[int, int]] = None

        while True:
            try:
                if args.no_sync:
                    f0, f1, f2, t = _read_3_unsynced(cap0, cap1, cap2)
                else:
                    f0, f1, f2, t = _read_synced_3(cap0, cap1, cap2)
                read_failures = 0
                last_frame_shape = (int(f0.shape[1]), int(f0.shape[0]))
            except Exception as e:
                read_failures += 1
                now = time.time()
                if now - last_err_print > 1.0:
                    print(f"[capture] read failed x{read_failures}: {e}")
                    print("[capture] Tip: try --no-sync or different indices: --cam0 0 --cam1 2 --cam2 1")
                    last_err_print = now
                w, h = (last_frame_shape if last_frame_shape is not None else (640, 480))
                ph = _make_placeholder(w, h, ["CAPTURE ERROR", str(e), f"failures={read_failures}", "press q to quit"])
                cv2.imshow("cam0", ph)
                cv2.imshow("cam1", ph)
                cv2.imshow("cam2", ph)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                continue

            g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)

            if not calib_scaled:
                # Make intrinsics match the actual capture resolution.
                calib0 = _maybe_scale_calib_to_frame(calib0, f0, "cam0")
                calib1 = _maybe_scale_calib_to_frame(calib1, f1, "cam1")
                calib2 = _maybe_scale_calib_to_frame(calib2, f2, "cam2")
                calib_scaled = True

            if args.target == "aruco":
                r0, t0, v0 = estimate_pose_aruco(g0, calib0, args.dict_name, tuple(args.grid), args.marker_len, args.marker_sep)
                r1, t1, v1 = estimate_pose_aruco(g1, calib1, args.dict_name, tuple(args.grid), args.marker_len, args.marker_sep)
                r2, t2, v2 = estimate_pose_aruco(g2, calib2, args.dict_name, tuple(args.grid), args.marker_len, args.marker_sep)
            else:
                r0, t0, v0 = estimate_pose_chessboard(g0, calib0, tuple(args.chess), args.square)
                r1, t1, v1 = estimate_pose_chessboard(g1, calib1, tuple(args.chess), args.square)
                r2, t2, v2 = estimate_pose_chessboard(g2, calib2, tuple(args.chess), args.square)

            # Accumulate only if camera0 AND the other camera saw the target
            if r0 is not None and t0 is not None and r1 is not None and t1 is not None:
                R01, t01 = _relative_cam_pose_from_board(r0, t0, r1, t1)
                rots_01.append(R01)
                ts_01.append(t01)

            if r0 is not None and t0 is not None and r2 is not None and t2 is not None:
                R02, t02 = _relative_cam_pose_from_board(r0, t0, r2, t2)
                rots_02.append(R02)
                ts_02.append(t02)

            # Status overlay
            def put_status(img: np.ndarray, label: str, n: int) -> None:
                cv2.putText(img, f"{label} obs={n}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

            put_status(v0, "cam0", min(len(rots_01), len(rots_02)))
            put_status(v1, "cam1", len(rots_01))
            put_status(v2, "cam2", len(rots_02))

            cv2.imshow("cam0", v0)
            cv2.imshow("cam1", v1)
            cv2.imshow("cam2", v2)

            if (len(rots_01) >= int(args.min_obs)) and (len(rots_02) >= int(args.min_obs)):
                R01_m = average_rotations(rots_01)
                t01_m = np.mean(np.stack(ts_01, axis=0), axis=0)
                R02_m = average_rotations(rots_02)
                t02_m = np.mean(np.stack(ts_02, axis=0), axis=0)

                # Print occasionally
                if int(time.time() * 2) % 10 == 0:
                    print("\n--- Averaged poses (cam0 world) ---")
                    print("R_01:\n", R01_m)
                    print("t_01 (m):\n", t01_m.reshape(3))
                    print("R_02:\n", R02_m)
                    print("t_02 (m):\n", t02_m.reshape(3))

                    # Baselines (euclidean distances) for sanity-checking.
                    p0 = np.zeros(3, dtype=np.float64)
                    p1 = t01_m.reshape(3)
                    p2 = t02_m.reshape(3)
                    d01 = float(np.linalg.norm(p1 - p0))
                    d02 = float(np.linalg.norm(p2 - p0))
                    d12 = float(np.linalg.norm(p2 - p1))
                    print(f"baselines (m): d01={d01:.3f}  d02={d02:.3f}  d12={d12:.3f}")

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("r"):
                rots_01.clear()
                ts_01.clear()
                rots_02.clear()
                ts_02.clear()
                print("Reset accumulation")

        # Final output
        out: Dict[str, object] = {
            "camera0_world": {"R": np.eye(3).tolist(), "t_m": [0.0, 0.0, 0.0]},
            "observations": {"cam1": len(rots_01), "cam2": len(rots_02)},
        }

        if rots_01:
            R01_m = average_rotations(rots_01)
            t01_m = np.mean(np.stack(ts_01, axis=0), axis=0)
            out["camera1_in_cam0"] = {"R": R01_m.tolist(), "t_m": t01_m.reshape(3).tolist()}

        if rots_02:
            R02_m = average_rotations(rots_02)
            t02_m = np.mean(np.stack(ts_02, axis=0), axis=0)
            out["camera2_in_cam0"] = {"R": R02_m.tolist(), "t_m": t02_m.reshape(3).tolist()}

        print("\n=== FINAL ===")
        print(json.dumps(out, indent=2))

        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"Wrote: {args.out}")

        return 0

    finally:
        cap0.release()
        cap1.release()
        cap2.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
