"""camera_pose_viewer_pyvista.py

Interactive 3D visualization of camera poses (spacevoxel-style) using PyVista.

- Loads tri-camera (or N-camera) poses from a JSON like tri_cam_poses.json.
- Draws camera centers, axes, and (optionally) a simple pinhole frustum using intrinsics
  from cam*.yaml files if available.

World frame is cam0.

Install:
  pip install pyvista numpy opencv-python

Usage:
  python .\camera_pose_viewer_pyvista.py --poses .\calibration_output\tri_cam_poses.json

Options:
  python .\camera_pose_viewer_pyvista.py --poses .\calibration_output\tri_cam_poses.json --frustum
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


def _fs_read_mat(fs, *keys: str):
    import cv2

    for k in keys:
        node = fs.getNode(k)
        if not node.empty():
            m = node.mat()
            if m is not None and m.size != 0:
                return np.array(m, dtype=np.float64)
    return None


def _fs_read_str(fs, *keys: str) -> Optional[str]:
    for k in keys:
        node = fs.getNode(k)
        if not node.empty():
            s = node.string()
            if s:
                return str(s)
    return None


def _fs_read_int(fs, key: str) -> Optional[int]:
    m = _fs_read_mat(fs, key)
    if m is None:
        return None
    arr = np.array(m).reshape(-1)
    if arr.size < 1:
        return None
    return int(arr[0])


def load_intrinsics_from_yaml(path: Path) -> Optional[Intrinsics]:
    import cv2

    if not path.exists():
        return None

    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        return None

    try:
        model = (_fs_read_str(fs, "model", "camera_model") or "pinhole").strip().lower()
        K = _fs_read_mat(fs, "K_new" if model.startswith("fish") else "K", "camera_matrix", "cameraMatrix")
        if K is None:
            # Fallback: if fisheye but missing K_new, use K.
            K = _fs_read_mat(fs, "K", "camera_matrix", "cameraMatrix")
        if K is None:
            return None

        width = _fs_read_int(fs, "image_width")
        height = _fs_read_int(fs, "image_height")
        if width is None or height is None:
            # Optional image_size 2-vector
            wh = _fs_read_mat(fs, "image_size")
            if wh is not None:
                arr = np.array(wh).reshape(-1)
                if arr.size >= 2:
                    width = int(arr[0])
                    height = int(arr[1])

        if width is None or height is None:
            # Can't build frustum without a size.
            return None

        fx = float(K[0, 0])
        fy = float(K[1, 1])
        cx = float(K[0, 2])
        cy = float(K[1, 2])
        return Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=int(width), height=int(height))
    finally:
        fs.release()


def load_poses(path: Path) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    obj = json.loads(path.read_text(encoding="utf-8"))

    poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    poses[0] = (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))

    if "camera0_world" in obj:
        d0 = obj["camera0_world"]
        R0 = np.array(d0.get("R", np.eye(3)), dtype=np.float64).reshape(3, 3)
        t0 = np.array(d0.get("t_m", [0, 0, 0]), dtype=np.float64).reshape(3)
        poses[0] = (R0, t0)

    rx = re.compile(r"^camera(\d+)_in_cam0$")
    for k, v in obj.items():
        m = rx.match(k)
        if not m:
            continue
        idx = int(m.group(1))
        R = np.array(v["R"], dtype=np.float64).reshape(3, 3)
        t = np.array(v["t_m"], dtype=np.float64).reshape(3)
        poses[idx] = (R, t)

    return poses


def _make_axes_lines(origin: np.ndarray, R: np.ndarray, axis_len: float):
    # R maps camera coords into world (cam0).
    ex = R[:, 0] * axis_len
    ey = R[:, 1] * axis_len
    ez = R[:, 2] * axis_len
    return (
        (origin, origin + ex, (1.0, 0.0, 0.0)),
        (origin, origin + ey, (0.0, 1.0, 0.0)),
        (origin, origin + ez, (0.0, 0.5, 1.0)),
    )


def _frustum_points(intr: Intrinsics, depth: float) -> np.ndarray:
    # OpenCV camera convention: x right, y down, z forward.
    corners = np.array(
        [
            [0.0, 0.0],
            [float(intr.width - 1), 0.0],
            [float(intr.width - 1), float(intr.height - 1)],
            [0.0, float(intr.height - 1)],
        ],
        dtype=np.float64,
    )

    rays = []
    for u, v in corners:
        x = (u - intr.cx) / intr.fx
        y = (v - intr.cy) / intr.fy
        z = 1.0
        d = np.array([x, y, z], dtype=np.float64)
        d /= np.linalg.norm(d)
        rays.append(d * depth)

    # Camera center + 4 corner points at depth.
    pts = np.vstack([np.zeros((1, 3), dtype=np.float64), np.stack(rays, axis=0)])
    return pts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", type=str, required=True)
    ap.add_argument("--axis", type=float, default=0.10, help="Axis length (m)")
    ap.add_argument("--frustum", action="store_true", help="Draw a simple frustum if cam*.yaml sizes exist")
    ap.add_argument("--frustum-depth", type=float, default=0.30, help="Frustum depth (m)")
    ap.add_argument("--calib-dir", type=str, default=".", help="Folder containing cam*.yaml")
    args = ap.parse_args()

    poses_path = Path(args.poses)
    poses = load_poses(poses_path)

    try:
        import pyvista as pv
    except Exception:
        print("PyVista not installed. Install with: pip install pyvista")
        return 2

    plotter = pv.Plotter()
    plotter.set_background("black")

    # World axes at origin
    plotter.add_axes(line_width=2)
    plotter.show_grid(color="gray")

    ids = sorted(poses.keys())
    calib_dir = Path(args.calib_dir)

    # Labels
    label_points = []
    label_text = []

    for cam_id in ids:
        R, t = poses[cam_id]
        t = np.asarray(t, dtype=np.float64).reshape(3)

        # Camera center
        sphere = pv.Sphere(radius=float(args.axis) * 0.10, center=t.tolist())
        plotter.add_mesh(sphere, color="white")

        label_points.append(t)
        label_text.append(f"cam{cam_id}")

        # Axes
        for p0, p1, color in _make_axes_lines(t, R, float(args.axis)):
            line = pv.Line(p0.tolist(), p1.tolist())
            plotter.add_mesh(line, color=color, line_width=4)

        # Frustum (optional)
        if args.frustum:
            intr = load_intrinsics_from_yaml(calib_dir / f"cam{cam_id}.yaml")
            if intr is not None:
                pts_cam = _frustum_points(intr, float(args.frustum_depth))
                pts_world = (R @ pts_cam.T).T + t.reshape(1, 3)

                c = pts_world[0]
                p = pts_world[1:]

                # Edges: center->corners and rectangle
                edges = [
                    (c, p[0]),
                    (c, p[1]),
                    (c, p[2]),
                    (c, p[3]),
                    (p[0], p[1]),
                    (p[1], p[2]),
                    (p[2], p[3]),
                    (p[3], p[0]),
                ]
                for a, b in edges:
                    plotter.add_mesh(pv.Line(a.tolist(), b.tolist()), color=(1.0, 1.0, 0.0), line_width=2, opacity=0.6)

    plotter.add_point_labels(
        np.stack(label_points, axis=0),
        label_text,
        font_size=14,
        point_size=8,
        text_color="white",
        shape=None,
    )

    # Fit view
    plotter.reset_camera()
    plotter.show(title=str(poses_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
