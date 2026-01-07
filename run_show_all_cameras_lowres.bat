@echo off
setlocal

cd /d "%~dp0"

set PY="%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
set MAX_INDEX=10
set W=320
set H=240
set FPS=10

echo Trying DirectShow (dshow)...
%PY% "%~dp0show_all_cameras_lowres.py" --backend dshow --max-index %MAX_INDEX% --width %W% --height %H% --fps %FPS% --mjpeg

echo.
echo Trying MSMF...
%PY% "%~dp0show_all_cameras_lowres.py" --backend msmf --max-index %MAX_INDEX% --width %W% --height %H% --fps %FPS% --mjpeg

echo.
echo Done.
pause
