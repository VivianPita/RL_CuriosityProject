@echo off
REM Final experiments (roadmap steps 6-7): core + noisy TV + ICM-pixels, 95 runs, ~48 h in total.
REM Each double-click runs ONE session of about 3 hours, then stops cleanly: runs still going save a
REM checkpoint and continue at the next session. Run it again (about 16-17 times) until the window says
REM "ALL DONE". Sessions can be days apart. Results: runs\core, runs\noisy, runs\pixels, results\final.
cd /d "%~dp0.."
set LOG=%CD%\final_log.txt
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo ==== final session %date% %time% >> "%LOG%"
echo Test (circa 1 minuto)...
.venv\Scripts\python.exe -m pytest -q tests >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRORE: i test non passano, vedi final_log.txt
  pause
  exit /b 1
)
echo Sessione di circa 3 ore in corso: non chiudere questa finestra.
.venv\Scripts\python.exe -m curiosity.sweep --group all --parallel 4 --session-hours 3 --runs-root runs >> "%LOG%" 2>&1
echo Aggiornamento grafici...
.venv\Scripts\python.exe -m curiosity.analyze --runs-root runs --tags core noisy pixels --out results\final >> "%LOG%" 2>&1
echo ==== end final session %date% %time% >> "%LOG%"
echo.
findstr /C:"PROGRESS:" "%LOG%" > "%TEMP%\final_progress.txt"
for /f "delims=" %%l in (%TEMP%\final_progress.txt) do set LAST=%%l
echo %LAST%
echo Sessione finita. Rilancia questo script per la prossima sessione.
pause
