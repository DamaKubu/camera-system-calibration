"""multi_camera_relative_pose_features.py

Estimate relative camera poses from feature matching (no markers).

What it does
- Capture a single frame from each camera (or reload continuously).
- Undistort/remap (fisheye->pinhole) when calibration provides K_new.
- Detect and match features between a reference camera (cam0 by default) and each other camera.
- Compute Essential matrix with RANSAC and recover relative pose (R, t) using known intrinsics.
- Output a JSON similar to tri_cam_poses.json with camera{i}_in_cam0.

Important limitations
- Translation from two-view geometry is only known up to an unknown scale.
  By default, outputs t with arbitrary scale (unitless). If you provide a known baseline
  (e.g. cam0-cam2 distance in meters), we scale all translations so that
  ||t_0j|| matches that baseline.
- Requires sufficient overlap / shared scene texture and a mostly-static scene.

Dependencies: OpenCV, NumPy. (SIFT is optional; ORB is default.)

Usage (live 4 cams):
  python stereo_calibration/src/multi_camera_relative_pose_features.py \
    --cams 0 1 2 3 \
    --calibs cam0.yaml cam1.yaml cam2.yaml cam3.yaml \
    --capture-once \
    --out calibration_output/poses_features_4cam.json \
    --scale-baseline 0 2 0.98

Controls:
- q: quit
- c: (re)capture and compute poses

Notes
- This tool expects every non-reference camera to overlap with the reference camera.
  If your cameras don't all see the same scene, you need a pose-graph approach (not implemented here).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class CameraCalib:
    model: str
    K: np.ndarray
    D: np.ndarray
    K_new: Optional[np.ndarray] = None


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


def _scale_K(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64).copy()
    K[0, 0] *= float(sx)
    K[1, 1] *= float(sy)
    K[0, 2] *= float(sx)
    K[1, 2] *= float(sy)
    return K


def _build_undistort_maps(calib: CameraCalib, size_wh: Tuple[int, int]):
    w, h = int(size_wh[0]), int(size_wh[1])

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
        return mapx, mapy, np.array(Kp, dtype=np.float64)

    # pinhole
    mapx, mapy = cv2.initUndistortRectifyMap(
        cameraMatrix=calib.K,
        distCoeffs=calib.D,
        R=None,
        newCameraMatrix=calib.K,
        size=(w, h),
        m1type=cv2.CV_16SC2,
    )
    return mapx, mapy, np.array(calib.K, dtype=np.float64)


def _open_camera(index: int) -> cv2.VideoCapture:
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(int(index), int(backend))
        if cap.isOpened():
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            for _ in range(5):
                cap.grab()
            return cap
        cap.release()
    raise RuntimeError(f"Failed to open camera {index}")


def _grab_frames(caps: Sequence[cv2.VideoCapture]) -> List[np.ndarray]:
    # Best-effort sync
    for c in caps:
        c.grab()
    frames = []
    for c in caps:
        ok, f = c.retrieve()
        if not ok or f is None:
            raise RuntimeError("retrieve failed")
        frames.append(f)
    return frames


def _make_detector(name: str):
    name = name.lower()
    if name == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise RuntimeError("SIFT not available in this OpenCV build")
        return cv2.SIFT_create(nfeatures=4000)
    if name == "akaze":
        return cv2.AKAZE_create()
    # default ORB
    return cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=8)


def _match_and_pose(
    img0_gray: np.ndarray,
    img1_gray: np.ndarray,
    K: np.ndarray,
    detector,
    ratio: float,
    ransac_thresh_px: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """Returns (R_01, t_01, vis) mapping cam1 coords into cam0 coords.

    Uses Essential matrix and recoverPose.
    """

    kp0, des0 = detector.detectAndCompute(img0_gray, None)
    kp1, des1 = detector.detectAndCompute(img1_gray, None)

    vis = cv2.cvtColor(img1_gray, cv2.COLOR_GRAY2BGR)

    if des0 is None or des1 is None or len(kp0) < 50 or len(kp1) < 50:
        cv2.putText(vis, "Not enough features", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return None, None, vis

    is_binary = des0.dtype == np.uint8
    if is_binary:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    else:
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    knn = matcher.knnMatch(des0, des1, k=2)
    good = []
    for m, n in knn:
        if m.distance < ratio * n.distance:
            good.append(m)

    if len(good) < 30:
        cv2.putText(vis, f"Too few matches: {len(good)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return None, None, vis

    pts0 = np.float32([kp0[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts1 = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    # Use average focal length to express RANSAC threshold in normalized coords.
    f = 0.5 * (fx + fy)
    thresh_norm = float(ransac_thresh_px) / max(1e-6, f)

    E, inl = cv2.findEssentialMat(
        pts0,
        pts1,
        K,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=thresh_norm,
    )

    if E is None or inl is None:
        cv2.putText(vis, "findEssentialMat failed", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return None, None, vis

    inl = inl.reshape(-1).astype(bool)
    pts0_in = pts0[inl]
    pts1_in = pts1[inl]

    if pts0_in.shape[0] < 20:
        cv2.putText(vis, f"Too few inliers: {pts0_in.shape[0]}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return None, None, vis

    ok, R, t, _ = cv2.recoverPose(E, pts0_in, pts1_in, K)
    if ok < 10:
        cv2.putText(vis, "recoverPose failed", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return None, None, vis

    # We got a transform from cam0 to cam1 (depending on point order).
    # recoverPose returns R, t such that: x2 ~ R*x1 + t, mapping cam0 -> cam1.
    # We want cam1-in-cam0: X0 = R01*X1 + t01.
    R10 = R
    t10 = t.reshape(3, 1)

    R01 = R10.T
    t01 = -R10.T @ t10

    cv2.putText(
        vis,
        f"matches={len(good)} inliers={pts0_in.shape[0]}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    return R01, t01, vis


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", nargs="+", type=int, required=True, help="Camera indices, e.g. 0 1 2 3")
    ap.add_argument("--calibs", nargs="+", type=str, required=True, help="Calibration YAMLs, same length as --cams")
    ap.add_argument("--ref", type=int, default=0, help="Reference camera id (index in the --cams list)")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--detector", choices=["orb", "akaze", "sift"], default="orb")
    ap.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio test")
    ap.add_argument("--ransac-px", type=float, default=2.0, help="RANSAC threshold in pixels")
    ap.add_argument("--capture-once", action="store_true", help="Compute once at startup (no live loop)")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument(
        "--scale-baseline",
        nargs=3,
        type=float,
        metavar=("CAM_A", "CAM_B", "DIST_M"),
        default=None,
        help="Scale translations so that distance(camA, camB)=DIST_M (meters).",
    )

    args = ap.parse_args()

    cams: List[int] = [int(x) for x in args.cams]
    calib_paths: List[Path] = [Path(p) for p in args.calibs]
    if len(cams) != len(calib_paths):
        raise SystemExit("--cams and --calibs must be same length")

    if args.ref < 0 or args.ref >= len(cams):
        raise SystemExit("--ref is an index into --cams list (0..len-1)")

    calibs = [load_calibration_yaml(p) for p in calib_paths]

    caps = [_open_camera(i) for i in cams]
    for c in caps:
        c.set(cv2.CAP_PROP_FRAME_WIDTH, int(args.width))
        c.set(cv2.CAP_PROP_FRAME_HEIGHT, int(args.height))
        c.set(cv2.CAP_PROP_FPS, float(args.fps))

    # Build undistort maps lazily after first capture
    maps = [None for _ in cams]
    K_used = [None for _ in cams]

    detector = _make_detector(args.detector)

    def preprocess(i: int, frame_bgr: np.ndarray) -> np.ndarray:
        h0, w0 = frame_bgr.shape[:2]
        frame = cv2.resize(frame_bgr, (int(args.width), int(args.height)), interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]

        if maps[i] is None:
            calib = calibs[i]
            # scale K/K_new to resized frame
            sx = float(w) / float(w0)
            sy = float(h) / float(h0)
            calib_s = CameraCalib(
                model=calib.model,
                K=_scale_K(calib.K, sx, sy),
                D=calib.D,
                K_new=None if calib.K_new is None else _scale_K(calib.K_new, sx, sy),
            )
            mapx, mapy, Kp = _build_undistort_maps(calib_s, (w, h))
            maps[i] = (mapx, mapy)
            K_used[i] = Kp

        mapx, mapy = maps[i]
        und = cv2.remap(frame, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        gray = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
        return gray

    def compute(frames: List[np.ndarray]):
        grays = [preprocess(i, f) for i, f in enumerate(frames)]

        ref_i = int(args.ref)
        ref_gray = grays[ref_i]
        Kref = np.asarray(K_used[ref_i], dtype=np.float64)

        out = {
            "camera0_world": {"R": np.eye(3).tolist(), "t_m": [0.0, 0.0, 0.0]},
            "observations": {},
            "note": "feature-matching pose: translations are up to scale unless --scale-baseline was provided",
        }

        poses_t = {cams[ref_i]: np.zeros((3, 1), dtype=np.float64)}

        # Visual tiles
        vis_tiles = []

        for j in range(len(cams)):
            if j == ref_i:
                vis_tiles.append(cv2.cvtColor(ref_gray, cv2.COLOR_GRAY2BGR))
                continue

            R01, t01, vis = _match_and_pose(ref_gray, grays[j], Kref, detector, float(args.ratio), float(args.ransac_px))
            vis_tiles.append(vis)

            cam_id = cams[j]
            if R01 is None or t01 is None:
                out["observations"][f"cam{cam_id}"] = 0
                continue

            out[f"camera{cam_id}_in_cam0"] = {"R": R01.tolist(), "t_m": t01.reshape(3).tolist()}
            out["observations"][f"cam{cam_id}"] = 1
            poses_t[cam_id] = t01

        # Optional scaling
        if args.scale_baseline is not None:
            cam_a, cam_b, dist_m = args.scale_baseline
            cam_a = int(cam_a)
            cam_b = int(cam_b)
            if cam_a not in poses_t or cam_b not in poses_t:
                print("[scale] baseline cameras not both estimated; skipping scale")
            else:
                d_est = float(np.linalg.norm(poses_t[cam_b] - poses_t[cam_a]))
                if d_est > 1e-9:
                    s = float(dist_m) / d_est
                    print(f"[scale] d_est={d_est:.4f} -> d_target={float(dist_m):.4f} scale={s:.4f}")
                    for k in list(out.keys()):
                        if k.startswith("camera") and k.endswith("_in_cam0"):
                            t = np.array(out[k]["t_m"], dtype=np.float64).reshape(3)
                            out[k]["t_m"] = (t * s).tolist()
                else:
                    print("[scale] estimated baseline too small; skipping")

        return out, vis_tiles

    cv2.namedWindow("features_pose", cv2.WINDOW_NORMAL)

    try:
        frames = _grab_frames(caps)
        result, tiles = compute(frames)

        def show_tiles(tiles_: Sequence[np.ndarray]):
            # Simple horizontal strip
            tiles2 = [cv2.resize(t, (int(args.width), int(args.height)), interpolation=cv2.INTER_AREA) for t in tiles_]
            canvas = np.hstack(tiles2)
            cv2.putText(canvas, "c=recompute  q=quit", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("features_pose", canvas)

        show_tiles(tiles)

        if args.capture_once:
            if args.out:
                Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
                print(f"Wrote: {args.out}")
            print(json.dumps(result, indent=2))
            cv2.waitKey(0)
            return 0

        while True:
            k = cv2.waitKey(20) & 0xFF
            if k == ord("q"):
                break
            if k == ord("c"):
                frames = _grab_frames(caps)
                result, tiles = compute(frames)
                show_tiles(tiles)
                print(json.dumps(result, indent=2))
                if args.out:
                    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
                    print(f"Wrote: {args.out}")

            # Keep UI responsive
            time.sleep(0.01)

        return 0

    finally:
        for c in caps:
            c.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
