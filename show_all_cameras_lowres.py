"""show_all_cameras_lowres.py

Minimal OpenCV camera viewer to quickly debug multi-webcam setups.

- Tries to open a range of camera indices.
- Forces low resolution + FPS to reduce USB bandwidth.
- Shows all cameras that successfully deliver frames.

Hotkeys:
  q / ESC : quit

Examples:
  python .\show_all_cameras_lowres.py
  python .\show_all_cameras_lowres.py --max-index 12 --width 320 --height 240 --fps 10
  python .\show_all_cameras_lowres.py --backend dshow
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


_BACKENDS = {
    "any": cv2.CAP_ANY,
    "dshow": cv2.CAP_DSHOW,
    "msmf": cv2.CAP_MSMF,
}


@dataclass
class Cam:
    index: int
    backend_name: str
    cap: cv2.VideoCapture
    last_frame: Optional[np.ndarray] = None
    last_ok_time: float = 0.0
    fail_count: int = 0


def _open_cam(idx: int, backend_name: str, width: int, height: int, fps: float, mjpeg: bool) -> Optional[Cam]:
    backend = _BACKENDS[backend_name]
    cap = cv2.VideoCapture(int(idx), int(backend))
    if not cap.isOpened():
        cap.release()
        return None

    # Try to reduce bandwidth first.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    cap.set(cv2.CAP_PROP_FPS, float(fps))

    if mjpeg:
        try:
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        except Exception:
            pass

    # Warmup reads
    ok = False
    frame = None
    for _ in range(10):
        ok, frame = cap.read()
        if ok and frame is not None:
            break

    if not ok or frame is None:
        cap.release()
        return None

    cam = Cam(index=idx, backend_name=backend_name, cap=cap, last_frame=frame, last_ok_time=time.time())
    return cam


def _make_tile(w: int, h: int, title: str, frame: Optional[np.ndarray], subtitle: str) -> np.ndarray:
    if frame is None:
        img = np.zeros((h, w, 3), dtype=np.uint8)
    else:
        img = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

    cv2.rectangle(img, (0, 0), (w - 1, 40), (0, 0, 0), -1)
    cv2.putText(img, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, subtitle, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-index", type=int, default=10, help="Scan camera indices 0..max_index inclusive")
    ap.add_argument("--backend", choices=list(_BACKENDS.keys()), default="dshow")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--mjpeg", action="store_true", help="Try to request MJPEG from the camera")
    ap.add_argument("--tile", type=int, nargs=2, metavar=("TW", "TH"), default=(320, 240))
    args = ap.parse_args()

    cams: List[Cam] = []
    for idx in range(0, int(args.max_index) + 1):
        cam = _open_cam(idx, args.backend, args.width, args.height, args.fps, args.mjpeg)
        if cam is not None:
            cams.append(cam)
            print(f"Opened cam index={idx} backend={args.backend}")

    if not cams:
        print("No cameras opened.")
        print("Try: --backend msmf, or different indices, or unplug/replug cameras.")
        return 2

    cv2.namedWindow("all_cams", cv2.WINDOW_NORMAL)

    tw, th = int(args.tile[0]), int(args.tile[1])
    cols = int(np.ceil(np.sqrt(len(cams))))
    rows = int(np.ceil(len(cams) / cols))

    try:
        while True:
            now = time.time()

            tiles: List[np.ndarray] = []
            for cam in cams:
                ok, frame = cam.cap.read()
                if ok and frame is not None:
                    cam.last_frame = frame
                    cam.last_ok_time = now
                    cam.fail_count = 0
                else:
                    cam.fail_count += 1

                age = now - cam.last_ok_time
                subtitle = f"{args.width}x{args.height}@{args.fps:g}  age={age:0.2f}s  fails={cam.fail_count}"
                title = f"cam{cam.index} ({cam.backend_name})"
                tiles.append(_make_tile(tw, th, title, cam.last_frame, subtitle))

            # Grid layout
            pad = 6
            grid = np.zeros((rows * th + (rows + 1) * pad, cols * tw + (cols + 1) * pad, 3), dtype=np.uint8)
            grid[:] = (30, 30, 30)

            for i, tile in enumerate(tiles):
                r = i // cols
                c = i % cols
                y0 = pad + r * (th + pad)
                x0 = pad + c * (tw + pad)
                grid[y0 : y0 + th, x0 : x0 + tw] = tile

            cv2.imshow("all_cams", grid)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break

    finally:
        for cam in cams:
            cam.cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
