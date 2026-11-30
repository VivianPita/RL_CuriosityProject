@echo off
REM One-click setup on Windows: venv, PyTorch with CUDA, requirements, tests.
REM Double-click it, or run it from cmd/PowerShell. Output goes to setup_log.txt.
cd /d "%~dp0.."
set LOG=%CD%\setup_log.txt
echo ==== setup %date% %time% > "%LOG%"

echo [1/5] Ambiente virtuale .venv
if not exist .venv\Scripts\python.exe python -m venv .venv >> "%LOG%" 2>&1
if not exist .venv\Scripts\python.exe (
  echo ERRORE: impossibile creare .venv, vedi setup_log.txt
  echo ERROR: venv creation failed >> "%LOG%"
  pause
  exit /b 1
)
set PY=.venv\Scripts\python.exe
%PY% --version >> "%LOG%" 2>&1
%PY% -m pip install --upgrade pip >> "%LOG%" 2>&1

echo [2/5] PyTorch con CUDA (download di 2-3 GB, ci vuole qualche minuto)
%PY% -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1
if errorlevel 1 %PY% -m pip install torch --index-url https://download.pytorch.org/whl/cu126 >> "%LOG%" 2>&1

echo [3/5] Altri pacchetti
%PY% -m pip install -r requirements.txt >> "%LOG%" 2>&1

echo [4/5] Verifica GPU
echo ---- GPU check >> "%LOG%"
%PY% -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')" >> "%LOG%" 2>&1
nvidia-smi >> "%LOG%" 2>&1

echo [5/5] Test
echo ---- pytest >> "%LOG%"
%PY% -m pytest -q tests >> "%LOG%" 2>&1

echo ==== done %date% %time% >> "%LOG%"
echo.
echo Finito. Il risultato e' in setup_log.txt
pause
