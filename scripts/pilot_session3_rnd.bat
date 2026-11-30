@echo off
REM Pilot session 3/5: DoorKey-8x8, RND (4 values) x 3 seeds = 12 runs, ~3.5 h; then picks the 2 best values per bonus
REM Part of the pilot split into sessions of ~3-3.5 h (see docs/ROADMAP.md). Run the sessions in order;
REM each one can be stopped and run again: finished runs are skipped, only unfinished ones restart.
cd /d "%~dp0.."
set LOG=%CD%\pilot_log.txt
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo ==== pilot_session3_rnd.bat %date% %time% >> "%LOG%"
echo Test...
.venv\Scripts\python.exe -m pytest -q tests >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRORE: i test non passano, vedi pilot_log.txt
  pause
  exit /b 1
)
echo Sessione 3/5: RND su DoorKey-8x8, 12 run (circa 3 ore e mezza)
.venv\Scripts\python.exe -m curiosity.sweep --group pilot --only-method rnd --parallel 4 --runs-root runs >> "%LOG%" 2>&1
echo Scelta dei 2 coefficienti migliori per metodo
.venv\Scripts\python.exe -m curiosity.pilot_select --runs-root runs >> "%LOG%" 2>&1
if errorlevel 1 echo ATTENZIONE: pilot su DoorKey non completo, rilancia le sessioni 1-3 (vedi pilot_log.txt)
echo ==== end pilot_session3_rnd.bat %date% %time% >> "%LOG%"
echo.
echo Sessione finita. Log in pilot_log.txt
pause
