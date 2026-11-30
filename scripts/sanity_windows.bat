@echo off
REM Week-1 check: PPO alone on DoorKey-5x5. Output goes to sanity_log.txt.
cd /d "%~dp0.."
set LOG=%CD%\sanity_log.txt
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo Run di controllo su DoorKey-5x5 in corso (circa 10-30 minuti)...
echo ==== sanity %date% %time% > "%LOG%"
.venv\Scripts\python.exe -m curiosity.train --env doorkey5 --method none --seed 0 --total-steps 300000 --run-dir runs\sanity\doorkey5__none__tv-none__s0 >> "%LOG%" 2>&1
echo Grafici in results\sanity ...
.venv\Scripts\python.exe -m curiosity.analyze --runs-root runs\sanity --out results\sanity >> "%LOG%" 2>&1
echo ==== done %date% %time% >> "%LOG%"
echo.
echo Finito. Log in sanity_log.txt, grafici in results\sanity
pause
