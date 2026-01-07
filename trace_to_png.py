"""Convenience launcher for the workspace.

Usage examples:
  python trace_to_png.py --trace latest
  python trace_to_png.py --trace 20260106_122812
  python trace_to_png.py --trace calibration_output/motion_trace/20260106_122812/trace.csv

This delegates to stereo_calibration/src/trace_to_png.py.
"""

from __future__ import annotations

import runpy


def main() -> None:
    runpy.run_path("stereo_calibration/src/trace_to_png.py", run_name="__main__")


if __name__ == "__main__":
    main()
