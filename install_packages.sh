#!/bin/bash
# Quick Install Script for TVNet Dependencies
# Run this if you get "ModuleNotFoundError"

echo "============================================"
echo "   Installing TVNet Dependencies"
echo "============================================"
echo ""

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

echo "[1/3] Checking Python..."
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
    echo "Python found: $(python3 --version)"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
    echo "Python found: $(python --version)"
else
    echo "ERROR: Python not found! Please install Python 3.8 or higher."
    exit 1
fi
echo ""

echo "[2/3] Upgrading pip..."
$PYTHON_CMD -m pip install --upgrade pip
echo ""

echo "[3/3] Installing packages..."
echo "This may take several minutes..."
echo ""

if [ -f "TVNet_code/requirements.txt" ]; then
    echo "Installing from requirements.txt..."
    $PYTHON_CMD -m pip install -r TVNet_code/requirements.txt
else
    echo "Installing packages individually..."
    $PYTHON_CMD -m pip install "torch>=2.0.0"
    $PYTHON_CMD -m pip install "numpy>=1.24.0"
    $PYTHON_CMD -m pip install "pandas>=2.0.0"
    $PYTHON_CMD -m pip install "scikit-learn>=1.3.0"
    $PYTHON_CMD -m pip install "matplotlib>=3.7.0"
    $PYTHON_CMD -m pip install "scipy>=1.10.0"
    $PYTHON_CMD -m pip install "tqdm>=4.65.0"
    $PYTHON_CMD -m pip install "sktime>=0.24.0"
    $PYTHON_CMD -m pip install "patool>=2.0.0"
fi

echo ""
echo "============================================"
echo "  Installation Complete!"
echo "============================================"
echo ""
echo "You can now run the model with:"
echo "  cd TVNet_code"
echo "  python run.py [parameters]"
echo ""
