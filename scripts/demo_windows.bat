@echo off
REM Roadmap step 8: demo material. Replays 8 trained agents (20 episodes each, about 15-25 minutes in total)
REM and copies GIF, action plot, heatmap and summary of each into results\demo\<name>\.
REM Run it once, after all final runs are finished. It only reads the runs, it does not change them.
cd /d "%~dp0.."
set LOG=%CD%\demo_log.txt
echo ==== demo %date% %time% > "%LOG%"
echo Test del replay (circa 1 minuto)...
.venv\Scripts\python.exe -m pytest -q tests\test_train_smoke.py -k inspect >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRORE: il test del replay non passa, vedi demo_log.txt
  pause
  exit /b 1
)
call :one noisy\doorkey__rnd__tv-local__s0         rnd_doorkey_noisy_tv
call :one core\doorkey__rnd__tv-none__s0           rnd_doorkey_no_tv
call :one noisy\doorkey__count-obs__tv-local__s0   count_pixels_doorkey_noisy_tv
call :one noisy\doorkey__count__tv-local__s1       count_doorkey_noisy_tv
call :one noisy\doorkey__icm_pixels__tv-local__s0  icm_pixels_doorkey_noisy_tv
call :one core\multiroom__rnd__tv-none__s0         rnd_multiroom
call :one core\multiroom__icm__tv-none__s0         icm_multiroom
call :one core\keycorridor__rnd__tv-none__s0       rnd_keycorridor
echo ==== end demo %date% %time% >> "%LOG%"
echo.
echo Fatto: i risultati sono in results\demo (log in demo_log.txt).
pause
exit /b 0

:one
echo %2 ...
echo ---- %1 >> "%LOG%"
.venv\Scripts\python.exe -m curiosity.inspect_policy --run-dir runs\%1 --episodes 20 >> "%LOG%" 2>&1
if errorlevel 1 (
  echo   ERRORE su %1, vedi demo_log.txt
  exit /b 0
)
if not exist results\demo\%2 mkdir results\demo\%2
copy /y runs\%1\inspect\* results\demo\%2\ > nul
exit /b 0
