@echo off
REM Diagnosis: none / count / icm / rnd on DoorKey-8x8, 1 seed, 1M steps (50% of the budget),
REM 4 runs in parallel, then policy inspection of each trained agent. About 30-40 minutes.
REM Results: diagnosis\runs\...  (CSV + inspect\ folder with plots and a GIF), log in diagnose_log.txt
cd /d "%~dp0.."
set LOG=%CD%\diagnose_log.txt
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo ==== diagnose %date% %time% > "%LOG%"
echo [1/4] Test (anche un mini-addestramento di ogni metodo)
.venv\Scripts\python.exe -m pytest -q tests >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRORE: i test non passano, vedi diagnose_log.txt
  pause
  exit /b 1
)
echo [2/4] Addestramento di none, count, icm, rnd (circa 30-40 minuti)
.venv\Scripts\python.exe -m curiosity.sweep --group core --only-env doorkey --only-method none count icm rnd --seeds 0 --steps-scale 0.5 --parallel 4 --runs-root diagnosis\runs >> "%LOG%" 2>&1
echo [3/4] Ispezione delle policy
for %%m in (none count icm rnd) do .venv\Scripts\python.exe -m curiosity.inspect_policy --run-dir diagnosis\runs\core\doorkey__%%m__tv-none__s0 --episodes 20 >> "%LOG%" 2>&1
echo [4/4] Grafici
.venv\Scripts\python.exe -m curiosity.analyze --runs-root diagnosis\runs --out diagnosis\results >> "%LOG%" 2>&1
echo ==== done %date% %time% >> "%LOG%"
echo.
echo Finito. Log in diagnose_log.txt
pause
