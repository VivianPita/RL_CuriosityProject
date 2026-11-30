@echo off
REM Pilot session 5/5: MultiRoom-N4-S5 check, RND (2 values) + plain PPO x 3 seeds = 9 runs, ~2.5 h; then final choice and plots
REM Part of the pilot split into sessions of ~3-3.5 h (see docs/ROADMAP.md). Run the sessions in order;
REM each one can be stopped and run again: finished runs are skipped, only unfinished ones restart.
cd /d "%~dp0.."
set LOG=%CD%\pilot_log.txt
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo ==== pilot_session5_multiroom_b.bat %date% %time% >> "%LOG%"
echo Test...
.venv\Scripts\python.exe -m pytest -q tests >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRORE: i test non passano, vedi pilot_log.txt
  pause
  exit /b 1
)
echo Sessione 5/5: verifica su MultiRoom di RND e PPO, 9 run (circa 2 ore e mezza)
.venv\Scripts\python.exe -m curiosity.sweep --group pilot_mr --only-method rnd none --parallel 4 --runs-root runs >> "%LOG%" 2>&1
echo Scelta finale dei coefficienti e grafici
.venv\Scripts\python.exe -m curiosity.pilot_select --runs-root runs --final >> "%LOG%" 2>&1
.venv\Scripts\python.exe -m curiosity.analyze --runs-root runs\pilot --out results\pilot >> "%LOG%" 2>&1
echo Scelta finale in runs\pilot\final_choice.json
echo ==== end pilot_session5_multiroom_b.bat %date% %time% >> "%LOG%"
echo.
echo Sessione finita. Log in pilot_log.txt
pause
