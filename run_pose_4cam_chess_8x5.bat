@echo off
setlocal

cd /d "%~dp0"

set PY="%LOCALAPPDATA%\Programs\Python\Python313\python.exe"

echo.
echo === run_pose_4cam_chess_8x5.bat ===
echo CWD: %CD%
echo PY:  %PY%
echo SCRIPT: %CD%\stereo_calibration\src\multi_camera_relative_pose_target.py
echo.

REM Defaults: chessboard 8x5, square=0.065m
REM Edit cams/calibs if your indices differ.

%PY% "stereo_calibration\src\multi_camera_relative_pose_target.py" --cams 0 1 2 3 --calibs cam0.yaml cam1.yaml cam2.yaml cam3.yaml --target chess --square 0.065 --min-obs 50 --no-sync --out calibration_output\poses_4cam_target.json

pause
