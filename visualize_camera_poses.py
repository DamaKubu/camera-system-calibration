"""visualize_camera_poses.py

Visualize camera positions/orientations from tri_cam_poses.json (or similar).

- Plots camera centers and their axes in 3D.
- Prints pairwise baseline distances.
- Supports arbitrary number of cameras as long as JSON contains keys like:
    camera0_world
    camera1_in_cam0
    camera2_in_cam0
    ...

Usage:
  python .\visualize_camera_poses.py --poses .\calibration_output\tri_cam_poses.json

Notes:
- Requires matplotlib.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def _load(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _extract_poses(obj: Dict[str, object]) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    # camera0_world if present
    if "camera0_world" in obj:
        d0 = obj["camera0_world"]
        R0 = np.array(d0.get("R", np.eye(3)), dtype=np.float64).reshape(3, 3)
        t0 = np.array(d0.get("t_m", [0, 0, 0]), dtype=np.float64).reshape(3)
        poses[0] = (R0, t0)
    else:
        poses[0] = (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))

    rx = re.compile(r"^camera(\d+)_in_cam0$")
    for k, v in obj.items():
        m = rx.match(k)
        if not m:
            continue
        idx = int(m.group(1))
        d = v
        R = np.array(d["R"], dtype=np.float64).reshape(3, 3)
        t = np.array(d["t_m"], dtype=np.float64).reshape(3)
        poses[idx] = (R, t)

    return poses


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", type=str, required=True)
    ap.add_argument("--axis", type=float, default=0.1, help="Axis length in meters")
    args = ap.parse_args()

    poses_path = Path(args.poses)
    obj = _load(poses_path)
    poses = _extract_poses(obj)

    ids = sorted(poses.keys())
    pts = np.stack([poses[i][1] for i in ids], axis=0)

    # Print baselines
    print("Cameras:", ids)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            di = float(np.linalg.norm(poses[ids[j]][1] - poses[ids[i]][1]))
            print(f"d(cam{ids[i]}, cam{ids[j]}) = {di:.4f} m")

    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    except Exception as e:
        print("matplotlib not available, only printed distances.")
        print("Install: pip install matplotlib")
        return 0

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")

    # Draw points + axes
    axis_len = float(args.axis)
    for cam_id in ids:
        R, t = poses[cam_id]
        t = t.reshape(3)
        ax.scatter([t[0]], [t[1]], [t[2]])
        ax.text(t[0], t[1], t[2], f"cam{cam_id}")

        # Columns of R are camera basis vectors expressed in cam0
        ex = R[:, 0] * axis_len
        ey = R[:, 1] * axis_len
        ez = R[:, 2] * axis_len

        ax.plot([t[0], t[0] + ex[0]], [t[1], t[1] + ex[1]], [t[2], t[2] + ex[2]], color="r")
        ax.plot([t[0], t[0] + ey[0]], [t[1], t[1] + ey[1]], [t[2], t[2] + ey[2]], color="g")
        ax.plot([t[0], t[0] + ez[0]], [t[1], t[1] + ez[1]], [t[2], t[2] + ez[2]], color="b")

    # Make axes equal-ish
    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    span = np.max(maxs - mins)
    if not np.isfinite(span) or span < 1e-9:
        span = 1.0
    mid = 0.5 * (mins + maxs)
    ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
    ax.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
    ax.set_zlim(mid[2] - span / 2, mid[2] + span / 2)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(str(poses_path))

    plt.tight_layout()
    plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
