@echo off
rem Installs the libraries, then runs the quick demo (seconds) and asks before the full experiments (long).
cd /d "%~dp0"
set PY=
where py >nul 2>nul && set PY=py
if not defined PY (where python >nul 2>nul && set PY=python)
if not defined PY (echo Please install Python 3.10 or newer from python.org first.& pause & goto :eof)
%PY% -m pip install -r requirements.txt
echo.
echo ===== Quick demo: Q-Learning and SARSA vs BFS on boards 30 / 50 / 100 =====
%PY% quick_demo.py
echo.
choice /m "Run ALL experiments now (DQN, PPO, A2C, plots, advanced challenges; can take a long time)"
if errorlevel 2 goto :done
%PY% experiments.py
%PY% make_report.py
:done
echo Results and plots are in the results folder. The report is REPORT.md / REPORT.docx.
pause
