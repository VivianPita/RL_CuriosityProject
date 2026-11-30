@echo off
REM Diagnosis v2, after the bonus-scaling fixes (see docs/PROJECT_LOG.md):
REM  1) envcheck : plain PPO, 1M steps, on MultiRoom-N4-S5, KeyCorridorS3R3, MultiRoom-N6, KeyCorridorS4R3
REM  2) diagnosis: none / count / icm / rnd on DoorKey-8x8, 1M steps, new defaults
REM 4 runs in parallel, then policy inspection and plots. About 60-70 minutes.
REM Results: diagnosis_v2\runs\..., diagnosis_v2\results, log in diagnose_v2_log.txt
cd /d "%~dp0.."
set LOG=%CD%\diagnose_v2_log.txt
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo ==== diagnose v2 %date% %time% > "%LOG%"
echo [1/5] Test
.venv\Scripts\python.exe -m pytest -q tests >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRORE: i test non passano, vedi diagnose_v2_log.txt
  pause
  exit /b 1
)
echo [2/5] PPO da solo su MultiRoom e KeyCorridor (circa 30 minuti)
.venv\Scripts\python.exe -m curiosity.sweep --group envcheck --parallel 4 --runs-root diagnosis_v2\runs >> "%LOG%" 2>&1
echo [3/5] none, count, icm, rnd su DoorKey-8x8 con le correzioni (circa 30 minuti)
.venv\Scripts\python.exe -m curiosity.sweep --group diagnosis --parallel 4 --runs-root diagnosis_v2\runs >> "%LOG%" 2>&1
echo [4/5] Ispezione delle policy
for /d %%r in (diagnosis_v2\runs\envcheck\* diagnosis_v2\runs\diagnosis\*) do .venv\Scripts\python.exe -m curiosity.inspect_policy --run-dir %%r --episodes 20 >> "%LOG%" 2>&1
echo [5/5] Grafici
.venv\Scripts\python.exe -m curiosity.analyze --runs-root diagnosis_v2\runs --out diagnosis_v2\results >> "%LOG%" 2>&1
echo ==== done %date% %time% >> "%LOG%"
echo.
echo Finito. Log in diagnose_v2_log.txt
pause
