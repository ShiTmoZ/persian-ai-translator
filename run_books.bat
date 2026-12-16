@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment not found at "%PYTHON_EXE%".
    pause
    exit /b 1
)

echo Starting Bilingual Book Translator ^& Reader on http://127.0.0.1:8765 ...

start "" /b "%PYTHON_EXE%" -m uvicorn books.backend.api:app --host 127.0.0.1 --port 8765

timeout /t 2 /nobreak >nul

set "EDGE_EXE="
if exist "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe" set "EDGE_EXE=C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if exist "C:\Program Files\Microsoft\Edge\Application\msedge.exe" set "EDGE_EXE=C:\Program Files\Microsoft\Edge\Application\msedge.exe"

if defined EDGE_EXE (
    start "" "%EDGE_EXE%" --app=http://127.0.0.1:8765
) else (
    start "" "http://127.0.0.1:8765"
)

endlocal
