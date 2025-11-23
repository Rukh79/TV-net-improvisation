@echo off
REM Quick Install Script for TVNet Dependencies
REM Run this if you get "ModuleNotFoundError"

echo ============================================
echo    Installing TVNet Dependencies
echo ============================================
echo.

REM Find the script directory
set SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%"

echo [1/3] Checking Python...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found! Please install Python 3.8 or higher.
    echo Download from: https://www.python.org/downloads/
    pause
    exit /b 1
)
echo Python found!
echo.

echo [2/3] Upgrading pip...
python -m pip install --upgrade pip
echo.

echo [3/3] Installing packages...
echo This may take several minutes...
echo.

if exist "TVNet_code\requirements.txt" (
    echo Installing from requirements.txt...
    python -m pip install -r TVNet_code\requirements.txt
) else (
    echo Installing packages individually...
    python -m pip install torch>=2.0.0
    python -m pip install numpy>=1.24.0
    python -m pip install pandas>=2.0.0
    python -m pip install scikit-learn>=1.3.0
    python -m pip install matplotlib>=3.7.0
    python -m pip install scipy>=1.10.0
    python -m pip install tqdm>=4.65.0
    python -m pip install sktime>=0.24.0
    python -m pip install patool>=2.0.0
)

echo.
echo ============================================
echo   Installation Complete!
echo ============================================
echo.
echo You can now run the model with:
echo   cd TVNet_code
echo   python run.py [parameters]
echo.
pause
