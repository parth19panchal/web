@echo off
echo ==========================================
echo    Smart Credit System - Prototype Run
echo ==========================================
echo.
echo [1/2] Generating Synthetic Data...
python generate_data.py
if %errorlevel% neq 0 (
    echo Error generating data. Make sure pandas/numpy are installed.
    pause
    exit /b %errorlevel%
)

echo.
echo [2/2] Training ML Model and Generating Explanations...
python ml_pipeline_demo.py
if %errorlevel% neq 0 (
    echo Error running pipeline. Make sure xgboost/sklearn are installed.
    pause
    exit /b %errorlevel%
)

echo.
echo ==========================================
echo    Simulation Complete!
echo ==========================================
pause
