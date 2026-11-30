@echo off
REM Roadmap step 4 - pilot (about 14 hours; keep the laptop plugged in and disable sleep):
REM  1) DoorKey-8x8: count/icm/rnd x 4 values of int_coef x 3 seeds + plain PPO x 3 seeds, 2M steps (39 runs)
REM  2) pick the 2 best int_coef per bonus (curiosity.pilot_select)
REM  3) MultiRoom-N4-S5: those 2 values x 3 seeds + plain PPO x 3 seeds, 2M steps (21 runs)
REM  4) final choice of int_coef (curiosity.pilot_select --final) and plots
REM Results: runs\pilot\ (tracked by git), results\pilot\, log in pilot_log.txt.
REM If it stops (crash, reboot), just run it again: finished runs are skipped.
cd /d "%~dp0.."
set LOG=%CD%\pilot_log.txt
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo ==== pilot %date% %time% >> "%LOG%"
echo [1/6] Test
.venv\Scripts\python.exe -m pytest -q tests >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRORE: i test non passano, vedi pilot_log.txt
  pause
  exit /b 1
)
echo [2/6] Pilot su DoorKey-8x8: 39 run (circa 9 ore)
.venv\Scripts\python.exe -m curiosity.sweep --group pilot --parallel 4 --runs-root runs >> "%LOG%" 2>&1
echo [3/6] Scelta dei 2 coefficienti migliori per metodo
.venv\Scripts\python.exe -m curiosity.pilot_select --runs-root runs >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRORE nella scelta dei coefficienti, vedi pilot_log.txt
  pause
  exit /b 1
)
echo [4/6] Verifica su MultiRoom-N4-S5: 21 run (circa 5 ore)
.venv\Scripts\python.exe -m curiosity.sweep --group pilot_mr --parallel 4 --runs-root runs >> "%LOG%" 2>&1
echo [5/6] Scelta finale dei coefficienti
.venv\Scripts\python.exe -m curiosity.pilot_select --runs-root runs --final >> "%LOG%" 2>&1
echo [6/6] Grafici
.venv\Scripts\python.exe -m curiosity.analyze --runs-root runs\pilot --out results\pilot >> "%LOG%" 2>&1
echo ==== done %date% %time% >> "%LOG%"
echo.
echo Finito. Log in pilot_log.txt, scelta finale in runs\pilot\final_choice.json
pause
