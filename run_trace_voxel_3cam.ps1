param(
  [int]$cam0 = 0,
  [int]$cam1 = 1,
  [int]$cam2 = 2,
  [string]$calib0 = ".\\cam0.yaml",
  [string]$calib1 = ".\\cam1.yaml",
  [string]$calib2 = ".\\cam2.yaml",
  [string]$poses = ".\\calibration_output\\tri_cam_poses.json",
  [int]$procW = 320,
  [int]$procH = 240,
  [ValidateSet("frame","combined")] [string]$mask = "combined",
  [int]$ff = 4
)

$ErrorActionPreference = "Stop"

$scriptPath = ".\\stereo_calibration\\src\\live_motion_trace_voxel_3cam.py"

python $scriptPath `
  --cam0 $cam0 --cam1 $cam1 --cam2 $cam2 `
  --calib0 $calib0 --calib1 $calib1 --calib2 $calib2 `
  --poses $poses `
  --proc $procW $procH `
  --mask-mode $mask `
  --ff $ff
