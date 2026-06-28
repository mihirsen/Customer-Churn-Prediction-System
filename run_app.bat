@echo off
setlocal EnableExtensions

title ChurnInsight - Backend + Frontend

cd /d "%~dp0"

set HOST=127.0.0.1

echo.
echo ============================================================
echo   CHURNINSIGHT - BACKEND + FRONTEND
echo ============================================================
echo.

if not exist "venv\Scripts\python.exe" (
    echo ERROR: Virtual environment not found.
    echo Run: python -m venv venv
    echo.
    pause
    exit /b 1
)

dir /b "data\*.csv" >nul 2>&1
if errorlevel 1 (
    echo ERROR: No CSV file in data folder.
    echo Add your dataset to: %CD%\data\
    echo.
    pause
    exit /b 1
)

if not exist "models\random_forest.pkl" (
    echo NOTE: Models not found. Training pipeline first...
    echo.
    venv\Scripts\python.exe -u main.py
    if errorlevel 1 (
        echo Pipeline failed. Fix errors above and try again.
        pause
        exit /b 1
    )
    echo.
)

echo Checking for an available port...
for /f %%p in ('venv\Scripts\python.exe scripts\find_port.py 8000') do set PORT=%%p

if "%PORT%"=="" (
    echo ERROR: Could not find a free port between 8000-8020.
    echo Close other running servers or restart your PC.
    echo.
    pause
    exit /b 1
)

netstat -ano | findstr ":%PORT% " | findstr LISTENING >nul 2>&1
if not errorlevel 1 (
    echo Port %PORT% became busy. Trying again...
    for /f %%p in ('venv\Scripts\python.exe scripts\find_port.py 8001') do set PORT=%%p
)

echo.
echo   Backend  : FastAPI  (Scikit-learn, XGBoost, Pandas)
echo   Frontend : Dashboard UI (HTML / CSS / Chart.js)
echo   Data     : %CD%\data\
echo   URL      : http://%HOST%:%PORT%
echo.
echo ============================================================
echo.
echo Starting backend and frontend...
echo   Press Ctrl+C to stop the server.
echo.

timeout /t 2 /nobreak >nul
start "" "http://%HOST%:%PORT%"

venv\Scripts\python.exe -m uvicorn app.backend.main:app --host %HOST% --port %PORT%

if errorlevel 1 (
    echo.
    echo ERROR: Server failed to start on port %PORT%.
    echo Another app may be blocking ports. Try closing old terminals and run again.
    echo.
)

pause
