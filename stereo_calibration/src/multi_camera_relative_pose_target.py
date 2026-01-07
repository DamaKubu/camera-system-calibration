"""multi_camera_relative_pose_target.py

Relative pose estimation for an arbitrary number of cameras using a moving calibration target.

This is the "real" relative pose estimation (metric, in meters) like your 3-cam tool,
but generalized to N cameras.

How it works
- Detect a target in each camera frame (ArUco GridBoard or chessboard).
- Estimate board->camera pose per camera with solvePnP (or aruco.estimatePoseBoard).
- Use camera0 as world. For each other camera i, compute cam{i}_in_cam0 from the two
  board->cam poses (requires cam0 and cam{i} to see the target in the same frame).
- Accumulate many observations and average rotations/translations.

Why not "feature matching"?
- Two-view feature matching can recover translation only up to an unknown scale.
  A target with known geometry (chessboard square size / marker size) gives true meters.

Usage (4 cameras):
  python stereo_calibration/src/multi_camera_relative_pose_target.py \
    --cams 0 1 2 3 \
    --calibs cam0.yaml cam1.yaml cam2.yaml cam3.yaml \
    --target chess --chess 9 6 --square 0.065 \
    --min-obs 50 --no-sync \
    --out calibration_output/poses_4cam_target.json

Controls:
- q: quit (prints final, writes --out)
- r: reset accumulation

Notes
- Requires that cam0 overlaps with each other camera enough to see the target.
  (If not, you'd need chaining/pose-graph across cameras.)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Reuse the proven detection + math from the 3-cam script.
# Import as a sibling module so this file runs standalone.
from tri_camera_relative_pose import average_rotations, estimate_pose_aruco, estimate_pose_chessboard, load_calibration_yaml


def _rvec_tvec_to_Rt(rvec: np.ndarray, tvec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    t = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    return R, t


def _relative_cam_pose_from_board(
    rvec0: np.ndarray,
    tvec0: np.ndarray,
    rveci: np.ndarray,
    tveci: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (R_0i, t_0i) mapping cam{i} coords into cam0 coords."""

    R0, t0 = _rvec_tvec_to_Rt(rvec0, tvec0)
    Ri, ti = _rvec_tvec_to_Rt(rveci, tveci)

    R0i = R0 @ Ri.T
    t0i = t0 - R0i @ ti
    return R0i, t0i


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


def _read_frames_synced(caps: Sequence[cv2.VideoCapture]) -> List[np.ndarray]:
    for c in caps:
        c.grab()
    frames = []
    for c in caps:
        ok, f = c.retrieve()
        if not ok or f is None:
            raise RuntimeError("retrieve failed")
        frames.append(f)
    return frames


def _read_frames_unsynced(caps: Sequence[cv2.VideoCapture]) -> List[np.ndarray]:
    frames = []
    oks = []
    for c in caps:
        ok, f = c.read()
        oks.append(ok)
        frames.append(f)
    if not all(oks) or any(f is None for f in frames):
        raise RuntimeError(f"read failed oks={oks}")
    return frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", nargs="+", type=int, required=True, help="Camera indices, cam0 first")
    ap.add_argument("--calibs", nargs="+", type=str, required=True, help="Calibration YAMLs, same length as --cams")

    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)

    ap.add_argument("--target", choices=["aruco", "chess"], default="chess")

    # ArUco
    ap.add_argument("--dict", dest="dict_name", default="DICT_4X4_50")
    ap.add_argument("--grid", nargs=2, type=int, metavar=("MARKERS_X", "MARKERS_Y"), default=(5, 7))
    ap.add_argument("--marker-len", type=float, default=0.03)
    ap.add_argument("--marker-sep", type=float, default=0.006)

    # Chessboard
    ap.add_argument("--chess", nargs=2, type=int, metavar=("COLS", "ROWS"), default=(8, 5))
    ap.add_argument("--square", type=float, default=0.065, help="Chessboard square size in meters")

    ap.add_argument("--min-obs", type=int, default=25)
    ap.add_argument("--out", type=str, default=None)

    ap.add_argument("--no-sync", action="store_true", help="Use cap.read() per camera instead of grab/retrieve")

    args = ap.parse_args()

    cams: List[int] = [int(x) for x in args.cams]
    calib_paths: List[Path] = [Path(p) for p in args.calibs]
    if len(cams) != len(calib_paths):
        raise SystemExit("--cams and --calibs must be same length")

    calibs = [load_calibration_yaml(p) for p in calib_paths]

    caps = [_open_camera(i) for i in cams]
    if args.width is not None:
        for c in caps:
            c.set(cv2.CAP_PROP_FRAME_WIDTH, int(args.width))
    if args.height is not None:
        for c in caps:
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, int(args.height))

    # Accumulators per camera id (excluding cam0)
    rots_0i: DefaultDict[int, List[np.ndarray]] = defaultdict(list)
    ts_0i: DefaultDict[int, List[np.ndarray]] = defaultdict(list)

    # UI
    for idx in cams:
        cv2.namedWindow(f"cam{idx}", cv2.WINDOW_NORMAL)

    last_err_print = 0.0

    try:
        while True:
            try:
                frames = _read_frames_unsynced(caps) if args.no_sync else _read_frames_synced(caps)
            except Exception as e:
                now = time.time()
                if now - last_err_print > 1.0:
                    print(f"[capture] {e}")
                    last_err_print = now
                # still pump UI
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    break
                continue

            grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]

            rvecs: List[Optional[np.ndarray]] = []
            tvecs: List[Optional[np.ndarray]] = []
            viss: List[np.ndarray] = []

            for g, calib in zip(grays, calibs):
                if args.target == "aruco":
                    r, t, v = estimate_pose_aruco(g, calib, args.dict_name, tuple(args.grid), args.marker_len, args.marker_sep)
                else:
                    r, t, v = estimate_pose_chessboard(g, calib, tuple(args.chess), args.square)
                rvecs.append(r)
                tvecs.append(t)
                viss.append(v)

            # Accumulate relative poses: need cam0 and cam{i}
            r0 = rvecs[0]
            t0 = tvecs[0]
            if r0 is not None and t0 is not None:
                for j in range(1, len(cams)):
                    rj = rvecs[j]
                    tj = tvecs[j]
                    if rj is None or tj is None:
                        continue
                    R0j, t0j = _relative_cam_pose_from_board(r0, t0, rj, tj)
                    rots_0i[cams[j]].append(R0j)
                    ts_0i[cams[j]].append(t0j)

            # Overlay + show
            for cam_id, vis in zip(cams, viss):
                n = len(rots_0i[cam_id]) if cam_id in rots_0i else 0
                cv2.putText(vis, f"cam{cam_id} obs={n}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(vis, "q=quit r=reset", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow(f"cam{cam_id}", vis)

            # Print periodically when stable
            if all(len(rots_0i[cid]) >= int(args.min_obs) for cid in cams[1:] if cid in rots_0i):
                if int(time.time() * 2) % 10 == 0:
                    print("\n--- Averaged poses (cam0 world) ---")
                    for cid in cams[1:]:
                        if cid not in rots_0i or not rots_0i[cid]:
                            continue
                        Rm = average_rotations(rots_0i[cid])
                        tm = np.mean(np.stack(ts_0i[cid], axis=0), axis=0).reshape(3)
                        print(f"cam{cid}:")
                        print("R:\n", Rm)
                        print("t (m):", tm)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("r"):
                rots_0i.clear()
                ts_0i.clear()
                print("Reset accumulation")

        # Final output
        out: Dict[str, object] = {
            "camera0_world": {"R": np.eye(3).tolist(), "t_m": [0.0, 0.0, 0.0]},
            "observations": {f"cam{cid}": len(rots_0i[cid]) if cid in rots_0i else 0 for cid in cams[1:]},
        }

        for cid in cams[1:]:
            if cid not in rots_0i or not rots_0i[cid]:
                continue
            Rm = average_rotations(rots_0i[cid])
            tm = np.mean(np.stack(ts_0i[cid], axis=0), axis=0).reshape(3)
            out[f"camera{cid}_in_cam0"] = {"R": Rm.tolist(), "t_m": tm.tolist()}

        print("\n=== FINAL ===")
        print(json.dumps(out, indent=2))

        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"Wrote: {out_path}")

        return 0

    finally:
        for c in caps:
            c.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
