@echo off
echo ==========================================
echo    Installing Dependencies
echo ==========================================
echo.
echo Installing: xgboost, scikit-learn, imbalanced-learn, shap...
pip install pandas numpy xgboost scikit-learn==1.5.2 imbalanced-learn==0.12.4 shap

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Installation failed. Please check your internet connection or python setup.
    pause
    exit /b %errorlevel%
)

echo.
echo [SUCCESS] All packages installed!
echo You can now run 'run_simulation.bat' again.
pause
