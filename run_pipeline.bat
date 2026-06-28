@echo off
setlocal EnableExtensions

title Customer Churn Prediction Pipeline

cd /d "%~dp0"

echo.
echo ============================================================
echo   CUSTOMER CHURN PREDICTION - FULL PIPELINE
echo ============================================================
echo.
echo Project folder : %CD%
echo Python         : venv\Scripts\python.exe
echo Script         : main.py
echo.
echo This run will show each step live:
echo   1. Load dataset
echo   2. Exploratory Data Analysis (EDA)
echo   3. Preprocessing and missing value treatment
echo   4. Feature engineering
echo   5. Train Random Forest and XGBoost
echo   6. Evaluate models and save results
echo.
echo ============================================================
echo.

if not exist "venv\Scripts\python.exe" (
    echo ERROR: Virtual environment not found.
    echo Expected: %CD%\venv\Scripts\python.exe
    echo.
    pause
    exit /b 1
)

echo Data folder    : %CD%\data
echo.

if not exist "data\" (
    echo ERROR: data folder not found.
    echo Create this folder and add your CSV file:
    echo   %CD%\data\
    echo.
    pause
    exit /b 1
)

dir /b "data\*.csv" >nul 2>&1
if errorlevel 1 (
    echo ERROR: No CSV file found in data folder.
    echo Add your dataset here:
    echo   %CD%\data\customer_data.csv
    echo.
    pause
    exit /b 1
)

echo CSV file(s) in data folder:
dir /b "data\*.csv"
echo.
echo Starting pipeline...
echo.

venv\Scripts\python.exe -u main.py
set EXIT_CODE=%ERRORLEVEL%

echo.
echo ============================================================
if %EXIT_CODE% equ 0 (
    echo   PIPELINE FINISHED SUCCESSFULLY
    echo.
    echo   Check these outputs:
    echo     - outputs\eda\                  ^(EDA charts^)
    echo     - outputs\evaluation\           ^(model metrics^)
    echo     - models\random_forest.pkl
    echo     - models\xgboost.pkl
) else (
    echo   PIPELINE FAILED ^(exit code: %EXIT_CODE%^)
    echo   Scroll up to see the error message.
)
echo ============================================================
echo.
pause
exit /b %EXIT_CODE%
