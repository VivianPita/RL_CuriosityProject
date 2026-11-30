@echo off
REM ICM spinning: does a faster forward model (higher bonus_lr) stop the agent from turning in place?
REM ICM on DoorKey-8x8, bonus_lr 1e-4 (current) / 3e-4 / 1e-3, 3 seeds each, 1M steps, 4 in parallel.
REM About 1h40. Results: diagnosis_v3\runs, diagnosis_v3\results, log in icm_lr_log.txt
cd /d "%~dp0.."
set LOG=%CD%\icm_lr_log.txt
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo ==== icm_lr %date% %time% > "%LOG%"
echo [1/4] Test
.venv\Scripts\python.exe -m pytest -q tests >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRORE: i test non passano, vedi icm_lr_log.txt
  pause
  exit /b 1
)
echo [2/4] ICM con tre learning rate, 3 seed ciascuno (circa 1 ora e 40)
.venv\Scripts\python.exe -m curiosity.sweep --group icm_lr --parallel 4 --runs-root diagnosis_v3\runs >> "%LOG%" 2>&1
echo [3/4] Ispezione delle policy
for /d %%r in (diagnosis_v3\runs\icm_lr\*) do .venv\Scripts\python.exe -m curiosity.inspect_policy --run-dir %%r --episodes 20 >> "%LOG%" 2>&1
echo [4/4] Grafici
.venv\Scripts\python.exe -m curiosity.analyze --runs-root diagnosis_v3\runs --out diagnosis_v3\results >> "%LOG%" 2>&1
echo ==== done %date% %time% >> "%LOG%"
echo.
echo Finito. Log in icm_lr_log.txt
pause
