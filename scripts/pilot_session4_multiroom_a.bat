@echo off
REM Pilot session 4/5: MultiRoom-N4-S5 check, Count + ICM (2 values each) x 3 seeds = 12 runs, ~3 h
REM Part of the pilot split into sessions of ~3-3.5 h (see docs/ROADMAP.md). Run the sessions in order;
REM each one can be stopped and run again: finished runs are skipped, only unfinished ones restart.
cd /d "%~dp0.."
set LOG=%CD%\pilot_log.txt
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo ==== pilot_session4_multiroom_a.bat %date% %time% >> "%LOG%"
echo Test...
.venv\Scripts\python.exe -m pytest -q tests >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRORE: i test non passano, vedi pilot_log.txt
  pause
  exit /b 1
)
echo Sessione 4/5: verifica su MultiRoom di Count e ICM, 12 run (circa 3 ore)
.venv\Scripts\python.exe -m curiosity.sweep --group pilot_mr --only-method count icm --parallel 4 --runs-root runs >> "%LOG%" 2>&1
echo ==== end pilot_session4_multiroom_a.bat %date% %time% >> "%LOG%"
echo.
echo Sessione finita. Log in pilot_log.txt
pause
