"""trace_to_png.py

Create quick PNG visualizations for a recorded motion trace.

Input:
- trace.csv (from live_motion_trace_voxel.py)

Output (written next to the CSV by default):
- trace_plots.png (2x2 grid):
  - Z vs time
  - XZ trail
  - XY trail
  - YZ trail

No extra dependencies: uses only Python stdlib + NumPy + OpenCV.

Usage:
  python stereo_calibration/src/trace_to_png.py \
    --trace calibration_output/motion_trace/20260105_180614/trace.csv

Options:
  --out <path.png>      Output PNG path (default: alongside trace.csv)
  --w <int> --h <int>   Output resolution (default 1400x900)

Notes:
- Coordinates are in the LEFT RECTIFIED camera frame.
- Uses percentile ranges (2..98%) to reduce outlier-dominated scaling.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np


def _read_trace_csv(path: Path) -> Dict[str, np.ndarray]:
    rows = []
    with path.open(newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)

    if not rows:
        raise RuntimeError(f"No rows in {path}")

    def col(name: str) -> np.ndarray:
        return np.array([float(rr[name]) for rr in rows], dtype=np.float64)

    t = col("t_s")
    t = t - t[0]

    return {
        "t": t,
        "X": col("X_m"),
        "Y": col("Y_m"),
        "Z": col("Z_m"),
        "disp": col("disparity_px"),
        "uL": col("uL"),
        "vL": col("vL"),
        "uR": col("uR"),
        "vR": col("vR"),
    }


def _pct_range(a: np.ndarray, lo: float = 0.02, hi: float = 0.98) -> Tuple[float, float]:
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return 0.0, 1.0
    p_lo = float(np.quantile(a, lo))
    p_hi = float(np.quantile(a, hi))
    if not np.isfinite(p_lo) or not np.isfinite(p_hi) or abs(p_hi - p_lo) < 1e-12:
        mn = float(np.nanmin(a))
        mx = float(np.nanmax(a))
        if abs(mx - mn) < 1e-12:
            mx = mn + 1.0
        return mn, mx
    return p_lo, p_hi


def _draw_axes(img: np.ndarray, title: str, xlab: str, ylab: str) -> None:
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (80, 80, 80), 1)
    cv2.putText(img, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (230, 230, 230), 2, cv2.LINE_AA)
    cv2.putText(img, xlab, (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2, cv2.LINE_AA)
    cv2.putText(img, ylab, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2, cv2.LINE_AA)


def _map_to_plot(
    x: np.ndarray,
    y: np.ndarray,
    rect: Tuple[int, int, int, int],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> np.ndarray:
    x0, y0, x1, y1 = rect
    pw = max(1, x1 - x0)
    ph = max(1, y1 - y0)

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    xn = (x - x_min) / (x_max - x_min)
    yn = (y - y_min) / (y_max - y_min)
    xn = np.clip(xn, 0.0, 1.0)
    yn = np.clip(yn, 0.0, 1.0)

    px = (x0 + xn * (pw - 1)).astype(np.int32)
    py = (y1 - yn * (ph - 1)).astype(np.int32)

    return np.stack([px, py], axis=1)


def _draw_polyline_panel(
    panel: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    xlab: str,
    ylab: str,
    color=(0, 255, 0),
) -> None:
    panel[:] = (15, 15, 15)
    _draw_axes(panel, title, xlab, ylab)

    rect = (60, 70, panel.shape[1] - 20, panel.shape[0] - 45)

    x_min, x_max = _pct_range(x)
    y_min, y_max = _pct_range(y)

    pts = _map_to_plot(x, y, rect, x_min, x_max, y_min, y_max)
    if pts.shape[0] >= 2:
        cv2.polylines(panel, [pts], isClosed=False, color=color, thickness=2)
        cv2.circle(panel, tuple(pts[0]), 4, (0, 200, 200), -1)
        cv2.circle(panel, tuple(pts[-1]), 5, (0, 255, 255), -1)

    # Range labels
    cv2.putText(
        panel,
        f"x[{x_min:.2f},{x_max:.2f}]  y[{y_min:.2f},{y_max:.2f}]",
        (60, panel.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (170, 170, 170),
        2,
        cv2.LINE_AA,
    )


def make_plots(trace_csv: Path, out_png: Path, w: int, h: int) -> None:
    data = _read_trace_csv(trace_csv)

    t = data["t"]
    X = data["X"]
    Y = data["Y"]
    Z = data["Z"]

    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:] = (10, 10, 10)

    # 2x2 grid
    pad = 12
    cw = (w - 3 * pad) // 2
    ch = (h - 3 * pad) // 2

    panels = []
    for r in range(2):
        for c in range(2):
            x0 = pad + c * (cw + pad)
            y0 = pad + r * (ch + pad)
            x1 = x0 + cw
            y1 = y0 + ch
            panels.append((slice(y0, y1), slice(x0, x1)))

    p0 = canvas[panels[0]]
    p1 = canvas[panels[1]]
    p2 = canvas[panels[2]]
    p3 = canvas[panels[3]]

    _draw_polyline_panel(p0, t, Z, title="Z depth vs time", xlab="time (s)", ylab="Z (m)", color=(0, 255, 0))
    _draw_polyline_panel(p1, X, Z, title="XZ trail", xlab="X (m)", ylab="Z (m)", color=(0, 255, 0))
    _draw_polyline_panel(p2, X, Y, title="XY trail", xlab="X (m)", ylab="Y (m)", color=(0, 255, 0))
    _draw_polyline_panel(p3, Y, Z, title="YZ trail", xlab="Y (m)", ylab="Z (m)", color=(0, 255, 0))

    # Footer
    cv2.putText(
        canvas,
        f"Trace: {trace_csv.as_posix()} | N={len(t)}",
        (12, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 180, 180),
        2,
        cv2.LINE_AA,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_png), canvas):
        raise RuntimeError(f"Failed to write {out_png}")


def _resolve_trace_arg(trace_arg: str) -> Path:
    """Resolve --trace argument to an existing trace.csv.

    Accepts:
    - direct path to trace.csv
    - path to a session directory containing trace.csv
    - a timestamp like 20260106_122812 (resolved under calibration_output/motion_trace/<ts>/trace.csv)
    - 'latest' (most recent session under calibration_output/motion_trace that contains trace.csv)
    """

    s = str(trace_arg).strip().strip('"').strip("'")
    if not s:
        raise FileNotFoundError("Empty --trace")

    p = Path(s)
    if p.exists():
        if p.is_dir():
            candidate = p / "trace.csv"
            if candidate.exists():
                return candidate
            raise FileNotFoundError(f"No trace.csv in directory: {p}")
        return p

    root = Path("calibration_output") / "motion_trace"
    if s.lower() == "latest":
        if not root.exists():
            raise FileNotFoundError(f"No folder: {root}")
        sessions = sorted([d for d in root.iterdir() if d.is_dir()], key=lambda d: d.name)
        for d in reversed(sessions):
            candidate = d / "trace.csv"
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"No trace.csv found under: {root}")

    # Timestamp
    candidate = root / s / "trace.csv"
    if candidate.exists():
        return candidate

    raise FileNotFoundError(
        "Could not resolve --trace. Provide a path to trace.csv, a session folder, a timestamp like 20260106_122812, or 'latest'. "
        f"Got: {trace_arg}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--trace",
        required=True,
        type=str,
        help="Path to trace.csv, a session folder, a timestamp like 20260106_122812, or 'latest'",
    )
    ap.add_argument("--out", type=Path, default=None, help="Output PNG path")
    ap.add_argument("--w", type=int, default=1400)
    ap.add_argument("--h", type=int, default=900)
    args = ap.parse_args()

    trace_csv = _resolve_trace_arg(str(args.trace))
    out_png = args.out if args.out is not None else trace_csv.with_name("trace_plots.png")

    make_plots(trace_csv, out_png, int(args.w), int(args.h))
    print(f"Wrote: {out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
