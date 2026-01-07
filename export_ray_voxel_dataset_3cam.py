"""export_ray_voxel_dataset_3cam.py

Creates an offline dataset compatible with Pixeltovoxelprojector's ray_voxel.exe.

It captures a short sequence from 3 cameras, optionally undistorts/remaps each
into a pinhole-like view, and writes:
- <out_dir>/images/*.png
- <out_dir>/metadata.json

The metadata format is the same array that ray_voxel.cpp expects, with extra
fields it can now read:
- camera_position: [x,y,z]
- R: 3x3 camera->world matrix
- K: 3x3 intrinsics (for the saved images)

World frame is cam0.
Units: meters.

Usage:
  python .\export_ray_voxel_dataset_3cam.py \
    --cam0 0 --cam1 1 --cam2 2 \
    --calib0 .\cam0.yaml --calib1 .\cam1.yaml --calib2 .\cam2.yaml \
    --poses .\calibration_output\tri_cam_poses.json \
    --out .\calibration_output\ray_voxel_dataset \
    --frames 120 --fps 15 --size 320 240

Then run ray_voxel.exe (after rebuilding):
  .\ray_voxel.exe <out>/metadata.json <out>/images <out>/voxels.bin 200 0.05 0 0 1 8
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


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


class CameraCalib:
    def __init__(self, model: str, K: np.ndarray, D: np.ndarray, K_new: Optional[np.ndarray]) -> None:
        self.model = model
        self.K = K
        self.D = D
        self.K_new = K_new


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


def load_poses_json(path: Path):
    obj = json.loads(path.read_text(encoding="utf-8"))

    def pose_from(key: str):
        d = obj[key]
        R = np.array(d["R"], dtype=np.float64).reshape(3, 3)
        t = np.array(d["t_m"], dtype=np.float64).reshape(3)
        return R, t

    R0 = np.eye(3, dtype=np.float64)
    t0 = np.zeros(3, dtype=np.float64)
    R1, t1 = pose_from("camera1_in_cam0")
    R2, t2 = pose_from("camera2_in_cam0")
    return (R0, t0), (R1, t1), (R2, t2)


def _scale_K(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    K = np.asarray(K, dtype=np.float64).copy()
    K[0, 0] *= float(sx)
    K[1, 1] *= float(sy)
    K[0, 2] *= float(sx)
    K[1, 2] *= float(sy)
    return K


def _build_undistort_maps(calib: CameraCalib, size: Tuple[int, int]):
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
        return mapx, mapy, np.array(Kp, dtype=np.float64)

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


def _read_synced_3(cap0: cv2.VideoCapture, cap1: cv2.VideoCapture, cap2: cv2.VideoCapture):
    if not (cap0.grab() and cap1.grab() and cap2.grab()):
        raise RuntimeError("grab failed")
    ok0, f0 = cap0.retrieve()
    ok1, f1 = cap1.retrieve()
    ok2, f2 = cap2.retrieve()
    if not (ok0 and ok1 and ok2) or f0 is None or f1 is None or f2 is None:
        raise RuntimeError("retrieve failed")
    return f0, f1, f2


def main() -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Capture 3 camera streams, optionally remap/undistort to pinhole, and export a dataset "
            "(metadata.json + grayscale PNGs) for ray_voxel.exe."
        )
    )
    ap.add_argument("--cam0", type=int, default=0)
    ap.add_argument("--cam1", type=int, default=1)
    ap.add_argument("--cam2", type=int, default=2)
    ap.add_argument("--calib0", type=str, default="cam0.yaml")
    ap.add_argument("--calib1", type=str, default="cam1.yaml")
    ap.add_argument("--calib2", type=str, default="cam2.yaml")
    ap.add_argument("--poses", type=str, default=str(Path("calibration_output") / "tri_cam_poses.json"))
    ap.add_argument("--out", type=str, default=str(Path("calibration_output") / "ray_voxel_dataset"))
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--size", type=int, nargs=2, metavar=("W", "H"), default=(320, 240))
    ap.add_argument("--no-remap", action="store_true")
    args = ap.parse_args()

    calib0_path = Path(args.calib0)
    calib1_path = Path(args.calib1)
    calib2_path = Path(args.calib2)
    poses_path = Path(args.poses)

    missing = [p for p in (calib0_path, calib1_path, calib2_path, poses_path) if not p.exists()]
    if missing:
        print("Missing required files:")
        for p in missing:
            print(f"  - {p}")
        print("\nTip: run this from the 'STEREO CALIBRATION' folder, or pass explicit paths:")
        print(
            "  python .\\export_ray_voxel_dataset_3cam.py "
            "--calib0 .\\cam0.yaml --calib1 .\\cam1.yaml --calib2 .\\cam2.yaml "
            "--poses .\\calibration_output\\tri_cam_poses.json"
        )
        return 2

    out_dir = Path(args.out)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    calib0 = load_calibration_yaml(calib0_path)
    calib1 = load_calibration_yaml(calib1_path)
    calib2 = load_calibration_yaml(calib2_path)

    (R0, t0), (R1, t1), (R2, t2) = load_poses_json(poses_path)

    try:
        cap0 = _open_camera(int(args.cam0))
        cap1 = _open_camera(int(args.cam1))
        cap2 = _open_camera(int(args.cam2))
    except Exception as e:
        print(f"Failed to open cameras cam0={args.cam0} cam1={args.cam1} cam2={args.cam2}: {e}")
        print("Tip: try different indices: e.g. --cam0 0 --cam1 2 --cam2 1")
        return 3

    W, H = int(args.size[0]), int(args.size[1])

    # Scale intrinsics to the resized frame size (computed after first frame read)
    maps_built = False
    map0 = map1 = map2 = None
    K0p = K1p = K2p = None

    meta = []

    dt = 1.0 / max(1e-6, float(args.fps))

    try:
        for i in range(int(args.frames)):
            f0, f1, f2 = _read_synced_3(cap0, cap1, cap2)

            # Resize
            h0, w0 = f0.shape[:2]
            h1, w1 = f1.shape[:2]
            h2, w2 = f2.shape[:2]

            f0s = cv2.resize(f0, (W, H), interpolation=cv2.INTER_AREA)
            f1s = cv2.resize(f1, (W, H), interpolation=cv2.INTER_AREA)
            f2s = cv2.resize(f2, (W, H), interpolation=cv2.INTER_AREA)

            if not maps_built:
                c0 = CameraCalib(calib0.model, _scale_K(calib0.K, W / w0, H / h0), calib0.D, None if calib0.K_new is None else _scale_K(calib0.K_new, W / w0, H / h0))
                c1 = CameraCalib(calib1.model, _scale_K(calib1.K, W / w1, H / h1), calib1.D, None if calib1.K_new is None else _scale_K(calib1.K_new, W / w1, H / h1))
                c2 = CameraCalib(calib2.model, _scale_K(calib2.K, W / w2, H / h2), calib2.D, None if calib2.K_new is None else _scale_K(calib2.K_new, W / w2, H / h2))

                if not args.no_remap:
                    map0 = _build_undistort_maps(c0, (W, H))
                    map1 = _build_undistort_maps(c1, (W, H))
                    map2 = _build_undistort_maps(c2, (W, H))
                    K0p = map0[2]
                    K1p = map1[2]
                    K2p = map2[2]
                else:
                    # no remap: still provide K (use K_new for fisheye if present)
                    K0p = c0.K_new if c0.model.startswith("fish") and c0.K_new is not None else c0.K
                    K1p = c1.K_new if c1.model.startswith("fish") and c1.K_new is not None else c1.K
                    K2p = c2.K_new if c2.model.startswith("fish") and c2.K_new is not None else c2.K

                maps_built = True

            if maps_built and (not args.no_remap):
                f0s = cv2.remap(f0s, map0[0], map0[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                f1s = cv2.remap(f1s, map1[0], map1[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                f2s = cv2.remap(f2s, map2[0], map2[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

            # Save grayscale PNGs
            g0 = cv2.cvtColor(f0s, cv2.COLOR_BGR2GRAY)
            g1 = cv2.cvtColor(f1s, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(f2s, cv2.COLOR_BGR2GRAY)

            fn0 = f"cam0_{i:06d}.png"
            fn1 = f"cam1_{i:06d}.png"
            fn2 = f"cam2_{i:06d}.png"
            cv2.imwrite(str(img_dir / fn0), g0)
            cv2.imwrite(str(img_dir / fn1), g1)
            cv2.imwrite(str(img_dir / fn2), g2)

            # metadata entries
            meta.append(
                {
                    "camera_index": 0,
                    "frame_index": i,
                    "camera_position": [float(t0[0]), float(t0[1]), float(t0[2])],
                    "R": R0.tolist(),
                    "K": K0p.tolist(),
                    "image_file": fn0,
                }
            )
            meta.append(
                {
                    "camera_index": 1,
                    "frame_index": i,
                    "camera_position": [float(t1[0]), float(t1[1]), float(t1[2])],
                    "R": R1.tolist(),
                    "K": K1p.tolist(),
                    "image_file": fn1,
                }
            )
            meta.append(
                {
                    "camera_index": 2,
                    "frame_index": i,
                    "camera_position": [float(t2[0]), float(t2[1]), float(t2[2])],
                    "R": R2.tolist(),
                    "K": K2p.tolist(),
                    "image_file": fn2,
                }
            )

            time.sleep(dt)

    finally:
        cap0.release()
        cap1.release()
        cap2.release()

    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote dataset: {out_dir}")
    print(f"Images: {img_dir}")
    print(f"Metadata: {out_dir / 'metadata.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
