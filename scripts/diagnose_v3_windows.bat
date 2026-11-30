@echo off
REM Diagnosis v3 (roadmap steps 1-2), 3 seeds each, 1M steps, 4 runs in parallel, about 2h30:
REM  1) icm_lr  : ICM on DoorKey-8x8 with bonus_lr 1e-4 / 3e-4 / 1e-3   (does ICM stop spinning?)
REM  2) rnd_norm: RND on DoorKey-8x8 with per-pixel vs per-channel observation normalisation
REM Then policy inspection and plots. Results: diagnosis_v3\runs, diagnosis_v3\results, log in diagnose_v3_log.txt
cd /d "%~dp0.."
set LOG=%CD%\diagnose_v3_log.txt
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo ==== diagnose v3 %date% %time% > "%LOG%"
echo [1/5] Test
.venv\Scripts\python.exe -m pytest -q tests >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERRORE: i test non passano, vedi diagnose_v3_log.txt
  pause
  exit /b 1
)
echo [2/5] ICM con tre learning rate, 3 seed ciascuno (circa 1 ora e 40)
.venv\Scripts\python.exe -m curiosity.sweep --group icm_lr --parallel 4 --runs-root diagnosis_v3\runs >> "%LOG%" 2>&1
echo [3/5] RND con due normalizzazioni, 3 seed ciascuna (circa 1 ora)
.venv\Scripts\python.exe -m curiosity.sweep --group rnd_norm --parallel 4 --runs-root diagnosis_v3\runs >> "%LOG%" 2>&1
echo [4/5] Ispezione delle policy
for /d %%r in (diagnosis_v3\runs\icm_lr\* diagnosis_v3\runs\rnd_norm\*) do .venv\Scripts\python.exe -m curiosity.inspect_policy --run-dir %%r --episodes 20 >> "%LOG%" 2>&1
echo [5/5] Grafici
.venv\Scripts\python.exe -m curiosity.analyze --runs-root diagnosis_v3\runs --out diagnosis_v3\results >> "%LOG%" 2>&1
echo ==== done %date% %time% >> "%LOG%"
echo.
echo Finito. Log in diagnose_v3_log.txt
pause
