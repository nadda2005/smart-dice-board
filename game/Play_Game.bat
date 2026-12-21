@echo off
rem Opens Smart Dice Board. Uses a tiny local web server if Python is installed, otherwise opens the file directly.
cd /d "%~dp0"
set PY=
where py >nul 2>nul && set PY=py
if not defined PY (where python >nul 2>nul && set PY=python)
if not defined PY (
  echo Python was not found, opening index.html directly...
  start "" "%~dp0index.html"
  goto :eof
)
start "Smart Dice Board server" /min %PY% -m http.server 8000
timeout /t 2 >nul
start "" http://localhost:8000/index.html
echo The game is open in your browser at http://localhost:8000
echo Close the minimized "Smart Dice Board server" window when you finish.
pause
