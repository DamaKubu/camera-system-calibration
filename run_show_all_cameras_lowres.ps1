Set-Location "$PSScriptRoot"

# Low-bandwidth multi-cam debug viewer.
# Edit these defaults if you want.
$maxIndex = 10
$width = 320
$height = 240
$fps = 10

Write-Host "Trying DirectShow (dshow)..." -ForegroundColor Cyan
& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" "$PSScriptRoot\show_all_cameras_lowres.py" --backend dshow --max-index $maxIndex --width $width --height $height --fps $fps --mjpeg

Write-Host "If you still don't see all cameras, trying MSMF..." -ForegroundColor Cyan
& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" "$PSScriptRoot\show_all_cameras_lowres.py" --backend msmf --max-index $maxIndex --width $width --height $height --fps $fps --mjpeg
