import cv2
import numpy as np
import yaml

# ==========================
# USER PARAMETERS
# ==========================
CAMERA_INDEX = 0
CHESSBOARD_SIZE = (8, 5)     # inner corners (columns, rows)
SQUARE_SIZE = 0.065          # meters
NUM_IMAGES = 20
OUTPUT_FILE = "camera_intrinsics.yaml"

# ==========================
# PREPARE OBJECT POINTS
# ==========================
objp = np.zeros((CHESSBOARD_SIZE[0] * CHESSBOARD_SIZE[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD_SIZE[0], 0:CHESSBOARD_SIZE[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []  # 3D points in world space
imgpoints = []  # 2D points in image plane

# ==========================
# OPEN CAMERA
# ==========================
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise RuntimeError("Could not open camera")

print("Press SPACE to capture a valid chessboard image")
print("Press ESC to quit")

# ==========================
# CAPTURE LOOP
# ==========================
while len(objpoints) < NUM_IMAGES:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, CHESSBOARD_SIZE, None)

    display = frame.copy()

    if found:
        corners = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )
        cv2.drawChessboardCorners(display, CHESSBOARD_SIZE, corners, found)

    cv2.imshow("Calibration", display)
    key = cv2.waitKey(1)

    if key == 27:  # ESC
        break

    if key == 32 and found:  # SPACE
        objpoints.append(objp)
        imgpoints.append(corners)
        print(f"Captured image {len(objpoints)}/{NUM_IMAGES}")

# ==========================
# CALIBRATION
# ==========================
cap.release()
cv2.destroyAllWindows()

if len(objpoints) < 5:
    raise RuntimeError("Not enough valid images for calibration")

ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    gray.shape[::-1],
    None,
    None
)

# ==========================
# SAVE RESULTS
# ==========================
data = {
    "camera_matrix": camera_matrix.tolist(),
    "distortion_coefficients": dist_coeffs.tolist(),
    "reprojection_error": float(ret)
}

with open(OUTPUT_FILE, "w") as f:
    yaml.dump(data, f)

print("\nCalibration successful!")
print("Camera Matrix:\n", camera_matrix)
print("Distortion Coefficients:\n", dist_coeffs)
print("Reprojection Error:", ret)
print(f"Saved to {OUTPUT_FILE}")
