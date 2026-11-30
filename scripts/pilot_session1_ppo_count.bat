@echo off
REM Pilot session 1/5: DoorKey-8x8, plain PPO + Count (4 values) x 3 seeds = 15 runs, ~3.5 h
REM Part of the pilot split into sessions of ~3-3.5 h (see docs/ROADMAP.md). Run the sessions in order;
REM each one can be stopped and run again: finished runs are skipped, only unfinished ones restart.
cd /d "%~dp0.."
set LOG=%CD%\pilot_log.txt
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo ==== pilot_session1_ppo_count.bat %date% %time% >> "%LOG%"
echo Test...
.venv\Scripts\python.exe -m pytest -q tests >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRORE: i test non passano, vedi pilot_log.txt
  pause
  exit /b 1
)
echo Sessione 1/5: PPO e Count su DoorKey-8x8, 15 run (circa 3 ore e mezza)
.venv\Scripts\python.exe -m curiosity.sweep --group pilot --only-method none count --parallel 4 --runs-root runs >> "%LOG%" 2>&1
echo ==== end pilot_session1_ppo_count.bat %date% %time% >> "%LOG%"
echo.
echo Sessione finita. Log in pilot_log.txt
pause
