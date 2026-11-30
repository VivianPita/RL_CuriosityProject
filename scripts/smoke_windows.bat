@echo off
REM Smoke test: every method on DoorKey-8x8, 1 seed, 10% of the budget (200k steps), 4 runs in parallel.
REM Measures the real speed of ICM/RND/Count. Results go to runs_smoke\ (not tracked by git).
cd /d "%~dp0.."
set LOG=%CD%\smoke_log.txt
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo Smoke test di tutti i metodi su DoorKey-8x8 (4 run in parallelo, circa 10-20 minuti)...
echo ==== smoke %date% %time% > "%LOG%"
.venv\Scripts\python.exe -m curiosity.sweep --group core --only-env doorkey --seeds 0 --steps-scale 0.1 --parallel 4 --runs-root runs_smoke >> "%LOG%" 2>&1
.venv\Scripts\python.exe -m curiosity.analyze --runs-root runs_smoke --out runs_smoke\results >> "%LOG%" 2>&1
echo ==== done %date% %time% >> "%LOG%"
echo.
echo Finito. Log in smoke_log.txt, grafici in runs_smoke\results
pause
