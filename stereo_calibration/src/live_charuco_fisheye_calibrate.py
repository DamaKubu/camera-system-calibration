"""live_charuco_fisheye_calibrate.py

Production-grade intrinsic calibration for a wide/fisheye camera using a ChArUco board,
followed by a *deterministic* conversion into a virtual pinhole camera model suitable
for ray-casting pipelines (which typically assume no lens distortion).

Why this script exists
- Fisheye/wide lenses require a distortion model to be accurate.
- Many ray-casting / pinhole pipelines assume *no distortion*.
- Therefore we calibrate in OpenCV's fisheye model (K, D), then define a virtual
  pinhole intrinsics matrix K_new and undistort frames into that pinhole model.

Outputs
- Fisheye intrinsics: K (3x3) and D (4x1)
- Virtual pinhole intrinsics: K_new (3x3) with centered principal point
- Image resolution used for calibration
- Horizontal field-of-view derived from K_new (degrees)
- Saved as human-readable JSON and NumPy NPZ

Compatibility
- Python 3.9+
- OpenCV >= 4.5
- NumPy only (no other dependencies)

Controls
- c : capture current frame for calibration (if enough target corners)
- u : toggle undistortion preview (post-calibration)
- q : finish capture -> run calibration -> save -> enter post-calibration live preview

Notes on determinism
- OpenCV's calibration is deterministic for a fixed set of inputs and flags.
- This script avoids randomized sampling and uses fixed termination criteria.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


# =========================
# User-configurable settings
# =========================

# --- Calibration target selection ---
# Set to False to use a standard chessboard (no ArUco/ChArUco).
USE_CHARUCO = False

# --- Standard chessboard settings (metric, meters) ---
# IMPORTANT: OpenCV's chessboard APIs use the number of *inner corners*.
# Example: a board with 10x7 squares typically has 9x6 inner corners.
CHESSBOARD_INNER_CORNERS_X = 8
CHESSBOARD_INNER_CORNERS_Y = 5
CHESSBOARD_SQUARE_SIZE_M = 0.030  # meters

# --- ChArUco board geometry (metric, meters) ---
# These define the 3D coordinate system of the calibration target.
# squareLength is the chessboard square size; markerLength is the ArUco marker size.
SQUARES_X = 7
SQUARES_Y = 5
SQUARE_LENGTH_M = 0.030  # meters
MARKER_LENGTH_M = 0.022  # meters
# Only resolve ArUco symbols if OpenCV was built with aruco (opencv-contrib).
# This avoids hard-crashing in chessboard mode when using plain opencv-python.
if hasattr(cv2, "aruco") and hasattr(cv2.aruco, "DICT_4X4_1000"):
    ARUCO_DICT_ID = cv2.aruco.DICT_4X4_1000
else:
    ARUCO_DICT_ID = 0

# --- Capture settings ---
# Many stereo grabbers expose devices as indices 2/3 (depends on OS/drivers).
# The script tries indices in order and uses the first one that opens.


CAMERA_INDICES_TO_TRY = [2]

CAPTURE_WIDTH: Optional[int] = None  # e.g. 1280, or None to keep default
CAPTURE_HEIGHT: Optional[int] = None  # e.g. 720, or None to keep default

# How many accepted frames to collect before calibration is typically stable.
# (More is usually better; also ensure you vary board pose and position.)
MIN_ACCEPTED_FRAMES = 20

# Minimum number of interpolated ChArUco corners required to accept a frame.
# Too few corners makes calibration unstable and prone to local minima.
MIN_CHARUCO_CORNERS = 15

# Minimum number of chessboard corners required to accept a frame.
# Usually we require all corners; this is here to keep rejection logic symmetric.
MIN_CHESSBOARD_CORNERS = CHESSBOARD_INNER_CORNERS_X * CHESSBOARD_INNER_CORNERS_Y

# --- Fisheye calibration settings ---
# Fisheye model uses 4 distortion coefficients.
FISHEYE_CALIB_FLAGS = (
    cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
    | cv2.fisheye.CALIB_CHECK_COND
    | cv2.fisheye.CALIB_FIX_SKEW
)

# Termination criteria for iterative calibration.
CALIB_TERMINATION_CRITERIA = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    200,
    1e-6,
)

# --- Virtual pinhole conversion settings ---
# OpenCV offers a principled way to choose the new intrinsics via "balance".
# balance=0 -> minimal black areas (more cropping / narrower FOV)
# balance=1 -> keep all pixels (more black borders / wider FOV)
PINHOLE_BALANCE = 0.0

# fov_scale can enlarge (>1) or shrink (<1) the effective FOV.
# Keep at 1.0 unless you have a specific reason.
PINHOLE_FOV_SCALE = 1.0

# Optional output scaling for undistorted images.
# 1.0 keeps native resolution; <1 downscales; >1 upscales.
UNDISTORT_SCALE = 1.0

# --- Output ---
OUTPUT_DIR = Path("calibration_output")
OUTPUT_BASENAME = "fisheye_to_pinhole_intrinsics"

# --- UX ---
WINDOW_NAME = "Fisheye Calibration (Target Corners)"
POSTVIEW_WINDOW_NAME = "Post-Calibration Preview"


# =========================
# Small data structures
# =========================


@dataclass(frozen=True)
class BoardConfig:
    squares_x: int
    squares_y: int
    square_length_m: float
    marker_length_m: float
    aruco_dict_id: int


@dataclass(frozen=True)
class ChessboardConfig:
    inner_corners_x: int
    inner_corners_y: int
    square_size_m: float


@dataclass(frozen=True)
class CalibrationResult:
    image_size: Tuple[int, int]  # (width, height)
    k_fisheye: np.ndarray  # 3x3
    d_fisheye: np.ndarray  # 4x1
    rms: float


@dataclass(frozen=True)
class PinholeModel:
    image_size: Tuple[int, int]  # (width, height)
    k_new: np.ndarray  # 3x3
    map1: np.ndarray
    map2: np.ndarray
    fov_x_degrees: float


# =========================
# OpenCV ArUco compatibility
# =========================


def _aruco_detector_parameters():
    """Create ArUco detector parameters across OpenCV versions.

    OpenCV 4.5 typically uses DetectorParameters_create(), while newer versions
    also expose DetectorParameters(). We support both.
    """

    if hasattr(cv2.aruco, "DetectorParameters"):
        return cv2.aruco.DetectorParameters()
    return cv2.aruco.DetectorParameters_create()


def _create_charuco_board(cfg: BoardConfig):
    dictionary = cv2.aruco.getPredefinedDictionary(cfg.aruco_dict_id)

    # OpenCV 4.5: CharucoBoard_create
    if hasattr(cv2.aruco, "CharucoBoard_create"):
        board = cv2.aruco.CharucoBoard_create(
            cfg.squares_x,
            cfg.squares_y,
            cfg.square_length_m,
            cfg.marker_length_m,
            dictionary,
        )
        return dictionary, board

    # Newer OpenCV: CharucoBoard(...) constructor
    if hasattr(cv2.aruco, "CharucoBoard"):
        board = cv2.aruco.CharucoBoard(
            (cfg.squares_x, cfg.squares_y),
            cfg.square_length_m,
            cfg.marker_length_m,
            dictionary,
        )
        return dictionary, board

    raise RuntimeError(
        "cv2.aruco.CharucoBoard is unavailable. Ensure opencv-contrib-python is installed."
    )


def _chessboard_object_points(cfg: ChessboardConfig) -> np.ndarray:
    """Build a fixed 3D grid for a planar chessboard.

    We place the board on Z=0 plane. Scale is in meters.
    This produces object points compatible with cv2.fisheye.calibrate.
    """

    pattern_size = (int(cfg.inner_corners_x), int(cfg.inner_corners_y))
    if pattern_size[0] <= 1 or pattern_size[1] <= 1:
        raise ValueError("Chessboard inner corner counts must be > 1")
    if cfg.square_size_m <= 0:
        raise ValueError("Chessboard square size must be > 0")

    objp = np.zeros((pattern_size[0] * pattern_size[1], 3), dtype=np.float64)
    # Meshgrid uses (x,y) ordering; OpenCV chessboard returns corners in row-major order.
    grid_x, grid_y = np.meshgrid(
        np.arange(pattern_size[0], dtype=np.float64),
        np.arange(pattern_size[1], dtype=np.float64),
    )
    objp[:, 0] = grid_x.reshape(-1) * cfg.square_size_m
    objp[:, 1] = grid_y.reshape(-1) * cfg.square_size_m
    return objp.reshape(-1, 1, 3)


# =========================
# Core functions (required)
# =========================


def capture_frames(
    cap: cv2.VideoCapture,
    board_cfg: Optional[BoardConfig] = None,
    chessboard_cfg: Optional[ChessboardConfig] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], Tuple[int, int]]:
    """Capture calibration samples from a live stream.

    Returns:
        object_points_list: list of (N_i, 1, 3) float64
        image_points_list: list of (N_i, 1, 2) float64
        image_size: (width, height)

    Why we capture ChArUco corners (not raw marker corners)
    - ChArUco (ArUco + chessboard) gives sub-pixel refinement and strong ID
      correspondence, improving accuracy and stability.
    - We only accept frames with enough corners to constrain the fisheye model.
    """

    if (board_cfg is None) == (chessboard_cfg is None):
        raise ValueError("Provide exactly one of board_cfg (ChArUco) or chessboard_cfg (chessboard)")

    if chessboard_cfg is not None:
        pattern_size = (int(chessboard_cfg.inner_corners_x), int(chessboard_cfg.inner_corners_y))
        objp = _chessboard_object_points(chessboard_cfg)
    else:
        dictionary, board = _create_charuco_board(board_cfg)
        params = _aruco_detector_parameters()

    accepted_obj_points: List[np.ndarray] = []
    accepted_img_points: List[np.ndarray] = []

    last_status = ""
    show_help_once = True

    undistort_toggle_requested = False

    # Mouse capture support (left or right click).
    # We convert clicks into the same code path as pressing 'c' so behavior stays consistent.
    capture_requested_by_mouse = {"flag": False}

    def _on_mouse(event: int, _x: int, _y: int, _flags: int, _param) -> None:
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            capture_requested_by_mouse["flag"] = True

    # main() creates the window before calling capture_frames().
    cv2.setMouseCallback(WINDOW_NAME, _on_mouse)

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to read frame from camera.")

        h, w = frame.shape[:2]
        image_size = (w, h)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        overlay = frame.copy()

        # Two capture modes:
        # 1) Chessboard: detect *all* inner corners and refine subpixel.
        # 2) ChArUco: detect markers, then interpolate chessboard corners.
        chess_ok = False
        chess_corners = None

        charuco_corners = None
        charuco_ids = None

        if chessboard_cfg is not None:
            # findChessboardCorners is sensitive to blur; use adaptive thresholding
            # and normalization flags for robustness across lighting.
            chess_ok, corners = cv2.findChessboardCorners(
                gray,
                pattern_size,
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH
                | cv2.CALIB_CB_NORMALIZE_IMAGE
                | cv2.CALIB_CB_FAST_CHECK,
            )

            if chess_ok and corners is not None:
                # Subpixel refinement improves reprojection accuracy.
                # Window size is kept modest to avoid overfitting to noise.
                cv2.cornerSubPix(
                    gray,
                    corners,
                    winSize=(11, 11),
                    zeroZone=(-1, -1),
                    criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4),
                )
                chess_corners = corners
                cv2.drawChessboardCorners(overlay, pattern_size, chess_corners, chess_ok)

        else:
            marker_corners, marker_ids, _rejected = cv2.aruco.detectMarkers(
                gray, dictionary, parameters=params
            )

            if marker_ids is not None and len(marker_ids) > 0:
                cv2.aruco.drawDetectedMarkers(overlay, marker_corners, marker_ids)

                # Interpolate ChArUco corners from markers.
                interp_ok, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                    marker_corners, marker_ids, gray, board
                )

                if interp_ok is not None and int(interp_ok) > 0 and charuco_corners is not None:
                    cv2.aruco.drawDetectedCornersCharuco(
                        overlay, charuco_corners, charuco_ids, (0, 255, 0)
                    )

        # Status overlay
        accepted_n = len(accepted_obj_points)
        status_lines = [
            f"Accepted frames: {accepted_n} (min target: {MIN_ACCEPTED_FRAMES})",
            "Capture: c or mouse L/R click | u=toggle undistort(after calib) | q=calibrate+save",
        ]

        if show_help_once:
            print("Live capture started.")
            print("- Move/tilt the board across the frame for diverse coverage.")
            print("- Avoid motion blur; ensure good lighting and focus.")
            print("- Press 'c' to capture when corners look solid.")
            print("- Press 'q' to run calibration.")
            show_help_once = False

        cv2.putText(
            overlay,
            status_lines[0],
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            status_lines[1],
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if last_status:
            cv2.putText(
                overlay,
                last_status,
                (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow(WINDOW_NAME, overlay)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("u"):
            # UX requirement includes this key, but undistortion requires calibration.
            undistort_toggle_requested = not undistort_toggle_requested
            if undistort_toggle_requested:
                last_status = "Undistortion preview will be available after calibration."
            else:
                last_status = "Undistortion preview disabled."

        capture_now = (key == ord("c")) or capture_requested_by_mouse["flag"]
        if capture_now:
            capture_requested_by_mouse["flag"] = False
            if chessboard_cfg is not None:
                if not chess_ok or chess_corners is None:
                    last_status = "Rejected: chessboard not found."
                    continue

                num_corners = int(chess_corners.shape[0])
                if num_corners < MIN_CHESSBOARD_CORNERS:
                    last_status = (
                        f"Rejected: only {num_corners} corners (expected {MIN_CHESSBOARD_CORNERS})."
                    )
                    continue

                accepted_obj_points.append(objp.copy())
                accepted_img_points.append(np.asarray(chess_corners, dtype=np.float64).reshape(-1, 1, 2))
                last_status = f"Captured frame: {num_corners} chessboard corners accepted."
                print(
                    f"Accepted {len(accepted_obj_points):>3} | corners={num_corners:>3} | size={image_size}"
                )

            else:
                # Reject frames without enough ChArUco corners.
                if charuco_corners is None or charuco_ids is None:
                    last_status = "Rejected: no ChArUco corners detected."
                    continue

                num_corners = int(len(charuco_ids))
                if num_corners < MIN_CHARUCO_CORNERS:
                    last_status = (
                        f"Rejected: only {num_corners} ChArUco corners "
                        f"(min {MIN_CHARUCO_CORNERS})."
                    )
                    continue

                ids_flat = charuco_ids.flatten().astype(int)
                if np.any(ids_flat < 0) or np.any(ids_flat >= len(board.chessboardCorners)):
                    last_status = "Rejected: invalid corner IDs returned by detector."
                    continue

                obj_pts = np.asarray(board.chessboardCorners, dtype=np.float64)[ids_flat]
                obj_pts = obj_pts.reshape(-1, 1, 3)
                img_pts = np.asarray(charuco_corners, dtype=np.float64).reshape(-1, 1, 2)

                accepted_obj_points.append(obj_pts)
                accepted_img_points.append(img_pts)

                last_status = f"Captured frame: {num_corners} corners accepted."
                print(
                    f"Accepted {len(accepted_obj_points):>3} | corners={num_corners:>3} | size={image_size}"
                )

        if key == ord("q"):
            # Exit capture loop and calibrate.
            break

    return accepted_obj_points, accepted_img_points, image_size


def calibrate_fisheye(
    object_points_list: Sequence[np.ndarray],
    image_points_list: Sequence[np.ndarray],
    image_size: Tuple[int, int],
) -> CalibrationResult:
    """Calibrate fisheye intrinsics using OpenCV's fisheye camera model.

    Why fisheye.calibrate
    - The fisheye model captures strong radial distortion typical of wide lenses.
    - Using the correct model is essential; pinhole calibration on fisheye data
      yields biased intrinsics and poor edge accuracy.

    Returns:
        CalibrationResult containing K, D, and RMS reprojection error.
    """

    if len(object_points_list) != len(image_points_list):
        raise ValueError("object_points_list and image_points_list length mismatch")

    if len(object_points_list) < 3:
        raise ValueError(
            "Need at least 3 valid frames to calibrate; collect more diverse samples."
        )

    w, h = image_size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image_size: {image_size}")

    # Initial guesses: identity intrinsics is a safe start; calibration will optimize.
    # Using a reasonable initial K can sometimes improve convergence, but we avoid
    # magic estimates here to keep behavior deterministic and robust.
    k = np.eye(3, dtype=np.float64)
    d = np.zeros((4, 1), dtype=np.float64)

    rvecs: List[np.ndarray] = []
    tvecs: List[np.ndarray] = []

    print("Running cv2.fisheye.calibrate...")
    rms, k, d, rvecs, tvecs = cv2.fisheye.calibrate(
        objectPoints=list(object_points_list),
        imagePoints=list(image_points_list),
        image_size=image_size,
        K=k,
        D=d,
        rvecs=rvecs,
        tvecs=tvecs,
        flags=FISHEYE_CALIB_FLAGS,
        criteria=CALIB_TERMINATION_CRITERIA,
    )

    return CalibrationResult(image_size=image_size, k_fisheye=k, d_fisheye=d, rms=float(rms))


def build_pinhole_model(
    calib: CalibrationResult,
) -> PinholeModel:
    """Build a virtual pinhole camera model from fisheye calibration.

    Why create K_new
    - Ray-casting pipelines usually assume a linear pinhole projection.
    - We undistort fisheye images into a new image that follows that pinhole model.

    How K_new is chosen
    - OpenCV's estimateNewCameraMatrixForUndistortRectify provides a principled
      trade-off between preserving FOV and avoiding black borders.
    - We explicitly re-center the principal point (cx, cy) to the image center
      so the resulting rays are symmetric, which is typically desirable for
      downstream geometry and avoids accidental bias.

    Returns:
        PinholeModel including K_new and remap lookup tables.
    """

    w, h = calib.image_size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image size: {calib.image_size}")

    if UNDISTORT_SCALE <= 0:
        raise ValueError("UNDISTORT_SCALE must be > 0")

    new_w = int(round(w * UNDISTORT_SCALE))
    new_h = int(round(h * UNDISTORT_SCALE))
    new_size = (new_w, new_h)

    r = np.eye(3, dtype=np.float64)

    # Estimate a new camera matrix tailored for undistortion.
    k_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        K=calib.k_fisheye,
        D=calib.d_fisheye,
        image_size=calib.image_size,
        R=r,
        balance=float(PINHOLE_BALANCE),
        new_size=new_size,
        fov_scale=float(PINHOLE_FOV_SCALE),
    )

    # Keep principal point centered for symmetric ray casting.
    k_new = np.asarray(k_new, dtype=np.float64)
    k_new[0, 2] = (new_w - 1) * 0.5
    k_new[1, 2] = (new_h - 1) * 0.5

    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K=calib.k_fisheye,
        D=calib.d_fisheye,
        R=r,
        P=k_new,
        size=new_size,
        m1type=cv2.CV_16SC2,
    )

    # Horizontal FOV from pinhole intrinsics (assuming pixels are square-ish).
    # fov_x = 2 * atan(w / (2*fx))
    fx = float(k_new[0, 0])
    if fx <= 0:
        raise ValueError("Invalid fx in K_new; calibration produced non-positive focal length")

    fov_x_rad = 2.0 * math.atan(new_w / (2.0 * fx))
    fov_x_deg = float(np.degrees(fov_x_rad))

    return PinholeModel(
        image_size=new_size,
        k_new=k_new,
        map1=map1,
        map2=map2,
        fov_x_degrees=fov_x_deg,
    )


# =========================
# Saving outputs
# =========================


def _to_serializable_matrix(mat: np.ndarray) -> List[List[float]]:
    arr = np.asarray(mat, dtype=float)
    if arr.ndim != 2:
        raise ValueError("Expected 2D matrix")
    return arr.tolist()


def _to_serializable_vector(vec: np.ndarray) -> List[float]:
    arr = np.asarray(vec, dtype=float).reshape(-1)
    return arr.tolist()


def save_outputs(
    out_dir: Path,
    basename: str,
    board_cfg: Optional[BoardConfig],
    calib: CalibrationResult,
    pinhole: PinholeModel,
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{basename}.json"
    npz_path = out_dir / f"{basename}.npz"

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "opencv_version": cv2.__version__,
        "camera_model": {
            "source": "opencv_fisheye",
            "target": "virtual_pinhole",
            "assumptions": [
                "Input frames follow OpenCV fisheye model with intrinsics K and distortion D.",
                "Undistorted frames are generated by remapping into a distortion-free pinhole model K_new.",
                "Horizontal FOV is computed from K_new assuming pinhole projection.",
            ],
        },
        "calibration_target": (
            {
                "type": "charuco",
                "aruco_dictionary": "DICT_4X4_1000",
                "squaresX": board_cfg.squares_x,
                "squaresY": board_cfg.squares_y,
                "squareLength_m": board_cfg.square_length_m,
                "markerLength_m": board_cfg.marker_length_m,
            }
            if board_cfg is not None
            else {
                "type": "chessboard",
                "innerCornersX": CHESSBOARD_INNER_CORNERS_X,
                "innerCornersY": CHESSBOARD_INNER_CORNERS_Y,
                "squareSize_m": CHESSBOARD_SQUARE_SIZE_M,
            }
        ),
        "image": {
            "width": int(pinhole.image_size[0]),
            "height": int(pinhole.image_size[1]),
        },
        "intrinsics": {
            "K_fisheye": _to_serializable_matrix(calib.k_fisheye),
            "D_fisheye": _to_serializable_vector(calib.d_fisheye),
            "K_new": _to_serializable_matrix(pinhole.k_new),
        },
        "quality": {
            "rms_reprojection_error": float(calib.rms),
        },
        "derived": {
            "fov_degrees_horizontal": float(pinhole.fov_x_degrees),
        },
        "mapping_to_ray_casting": {
            "pixel_to_ray": [
                "Given pixel (u,v) in undistorted image with size (width,height):",
                "x = (u - cx) / fx,  y = (v - cy) / fy, ray = normalize([x, y, 1]).",
                "Use K_new to get fx,fy,cx,cy.",
            ],
        },
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    np.savez(
        npz_path,
        image_width=int(pinhole.image_size[0]),
        image_height=int(pinhole.image_size[1]),
        K_fisheye=np.asarray(calib.k_fisheye, dtype=np.float64),
        D_fisheye=np.asarray(calib.d_fisheye, dtype=np.float64),
        K_new=np.asarray(pinhole.k_new, dtype=np.float64),
        fov_degrees_horizontal=float(pinhole.fov_x_degrees),
    )

    return json_path, npz_path


# =========================
# Main application flow
# =========================


def _require_opencv_version(min_version: Tuple[int, int] = (4, 5)) -> None:
    parts = cv2.__version__.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1])
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"Unable to parse OpenCV version: {cv2.__version__}") from exc

    if (major, minor) < min_version:
        raise RuntimeError(
            f"OpenCV {min_version[0]}.{min_version[1]}+ required, found {cv2.__version__}"
        )


def _open_camera() -> cv2.VideoCapture:
    last_error: Optional[str] = None
    cap: Optional[cv2.VideoCapture] = None

    for idx in CAMERA_INDICES_TO_TRY:
        cap = cv2.VideoCapture(int(idx))
        if cap.isOpened():
            print(f"Using camera index: {int(idx)}")
            break
        last_error = f"Tried camera index {int(idx)} but could not open it."
        cap.release()
        cap = None

    if cap is None or not cap.isOpened():
        raise RuntimeError(
            (last_error or "Could not open any camera device.")
            + " Check device permissions and that no other app is using it."
        )

    # Apply requested capture resolution when specified.
    if CAPTURE_WIDTH is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(CAPTURE_WIDTH))
    if CAPTURE_HEIGHT is not None:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(CAPTURE_HEIGHT))

    return cap


def _stack_side_by_side(left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
    if left_bgr.shape[0] != right_bgr.shape[0]:
        # Resize to match heights (keeps UX stable across map scaling)
        target_h = min(left_bgr.shape[0], right_bgr.shape[0])
        left_bgr = cv2.resize(left_bgr, (int(left_bgr.shape[1] * target_h / left_bgr.shape[0]), target_h))
        right_bgr = cv2.resize(right_bgr, (int(right_bgr.shape[1] * target_h / right_bgr.shape[0]), target_h))

    return np.hstack([left_bgr, right_bgr])


def main() -> int:
    _require_opencv_version((4, 5))

    board_cfg: Optional[BoardConfig] = None
    chess_cfg: Optional[ChessboardConfig] = None

    if USE_CHARUCO:
        if not hasattr(cv2, "aruco"):
            raise RuntimeError(
                "cv2.aruco not found. Install OpenCV contrib build: `pip install opencv-contrib-python`."
            )

        board_cfg = BoardConfig(
            squares_x=int(SQUARES_X),
            squares_y=int(SQUARES_Y),
            square_length_m=float(SQUARE_LENGTH_M),
            marker_length_m=float(MARKER_LENGTH_M),
            aruco_dict_id=int(ARUCO_DICT_ID),
        )

        if board_cfg.squares_x <= 1 or board_cfg.squares_y <= 1:
            raise ValueError("ChArUco squaresX/squaresY must be > 1")
        if board_cfg.square_length_m <= 0 or board_cfg.marker_length_m <= 0:
            raise ValueError("squareLength and markerLength must be > 0")
        if board_cfg.marker_length_m >= board_cfg.square_length_m:
            raise ValueError("markerLength must be smaller than squareLength")

    else:
        chess_cfg = ChessboardConfig(
            inner_corners_x=int(CHESSBOARD_INNER_CORNERS_X),
            inner_corners_y=int(CHESSBOARD_INNER_CORNERS_Y),
            square_size_m=float(CHESSBOARD_SQUARE_SIZE_M),
        )

    cap = _open_camera()

    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        obj_pts_list, img_pts_list, image_size = capture_frames(
            cap,
            board_cfg=board_cfg,
            chessboard_cfg=chess_cfg,
        )

        if len(obj_pts_list) < MIN_ACCEPTED_FRAMES:
            print(
                f"Warning: only {len(obj_pts_list)} accepted frames collected. "
                f"Recommended minimum is {MIN_ACCEPTED_FRAMES}. Calibration may be less stable."
            )

        calib = calibrate_fisheye(obj_pts_list, img_pts_list, image_size)
        print(f"Calibration done. RMS reprojection error: {calib.rms:.6f}")
        print("Fisheye K:\n", calib.k_fisheye)
        print("Fisheye D:\n", calib.d_fisheye.reshape(-1))

        pinhole = build_pinhole_model(calib)
        print("Virtual pinhole K_new:\n", pinhole.k_new)
        print(f"Horizontal FOV (from K_new): {pinhole.fov_x_degrees:.3f} deg")

        json_path, npz_path = save_outputs(OUTPUT_DIR, OUTPUT_BASENAME, board_cfg, calib, pinhole)
        print(f"Saved outputs:\n- {json_path}\n- {npz_path}")

        # Post-calibration preview: show distorted vs undistorted side-by-side.
        cv2.destroyWindow(WINDOW_NAME)
        cv2.namedWindow(POSTVIEW_WINDOW_NAME, cv2.WINDOW_NORMAL)
        show_undistorted = True

        print("Entering post-calibration live preview.")
        print("- Press 'u' to toggle undistortion preview")
        print("- Press 'q' to quit")

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Failed to read frame from camera during preview.")

            # Ensure the undistorted output is at pinhole.image_size.
            undistorted = cv2.remap(
                frame,
                pinhole.map1,
                pinhole.map2,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )

            if show_undistorted:
                left = frame
                # Resize the distorted view to match undistorted size for a clean side-by-side.
                left = cv2.resize(left, pinhole.image_size)
                stacked = _stack_side_by_side(left, undistorted)
                cv2.putText(
                    stacked,
                    "Distorted | Undistorted (virtual pinhole)",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(POSTVIEW_WINDOW_NAME, stacked)
            else:
                cv2.imshow(POSTVIEW_WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("u"):
                show_undistorted = not show_undistorted
            if key == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}")
        raise
