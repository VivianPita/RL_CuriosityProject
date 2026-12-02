@echo off
REM Technical check of the final runs: lancialo DOPO una sessione di final_session.bat (non mentre gira).
REM Controlla che pause e riprese non abbiano rovinato i dati e che nessuna run sia andata in errore.
REM Non modifica nulla. Stampa "OK" oppure l'elenco dei problemi, e salva lo stesso testo in check_log.txt.
cd /d "%~dp0.."
.venv\Scripts\python.exe -m curiosity.check_runs > check_log.txt 2>&1
type check_log.txt
echo.
pause
