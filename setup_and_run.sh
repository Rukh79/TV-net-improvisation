#!/bin/bash
# ==============================================================================
# TVNet Complete Setup and Run Script (Linux/Mac)
# This script will set up everything from scratch and run the model
# ==============================================================================

set -e  # Exit on error

# Default parameters
DATASET="${1:-ETTh1}"
TRAIN_EPOCHS="${2:-10}"
BATCH_SIZE="${3:-32}"
FEATURES="${4:-S}"
SEQ_LEN="${5:-96}"
PRED_LEN="${6:-96}"

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
WHITE='\033[1;37m'
NC='\033[0m' # No Color

echo -e "${CYAN}============================================${NC}"
echo -e "${CYAN}   TVNet Complete Setup and Run Script     ${NC}"
echo -e "${CYAN}============================================${NC}"
echo ""

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

echo -e "${YELLOW}[1/6] Checking Python installation...${NC}"
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
    PYTHON_VERSION=$(python3 --version)
    echo -e "${GREEN}  ✓ Found: $PYTHON_VERSION${NC}"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
    PYTHON_VERSION=$(python --version)
    echo -e "${GREEN}  ✓ Found: $PYTHON_VERSION${NC}"
else
    echo -e "${RED}  ✗ Python not found! Please install Python 3.8 or higher.${NC}"
    echo -e "${YELLOW}  Download from: https://www.python.org/downloads/${NC}"
    exit 1
fi

echo ""
echo -e "${YELLOW}[2/6] Setting up virtual environment...${NC}"
if [ ! -d ".venv" ]; then
    echo -e "${CYAN}  Creating new virtual environment...${NC}"
    $PYTHON_CMD -m venv .venv
    echo -e "${GREEN}  ✓ Virtual environment created${NC}"
else
    echo -e "${GREEN}  ✓ Virtual environment already exists${NC}"
fi

echo ""
echo -e "${YELLOW}[3/6] Activating virtual environment...${NC}"
source .venv/bin/activate
echo -e "${GREEN}  ✓ Virtual environment activated${NC}"

echo ""
echo -e "${YELLOW}[4/6] Upgrading pip...${NC}"
$PYTHON_CMD -m pip install --upgrade pip --quiet
echo -e "${GREEN}  ✓ pip upgraded${NC}"

echo ""
echo -e "${YELLOW}[GPU Detection] Checking for NVIDIA GPU (nvidia-smi)...${NC}"
GPU_DETECTED=0
# Allow skipping CUDA attempts via environment variable SKIP_CUDA=1
if [ -n "$SKIP_CUDA" ] && [ "$SKIP_CUDA" != "0" ]; then
    echo -e "${YELLOW}  SKIP_CUDA is set, skipping CUDA detection and CUDA wheel installs.${NC}"
    GPU_DETECTED=0
else
    if command -v nvidia-smi &> /dev/null; then
        echo -e "${GREEN}  NVIDIA driver found (nvidia-smi available).${NC}"
        GPU_DETECTED=1
        NVIDIA_INFO=$(nvidia-smi --query-gpu=gpu_name,driver_version --format=csv,noheader 2>/dev/null || true)
        if [ -n "$NVIDIA_INFO" ]; then
            echo -e "  GPU info: $NVIDIA_INFO"
        fi
    else
        echo -e "${YELLOW}  No nvidia-smi found. Will default to CPU install unless you choose a CUDA build.${NC}"
    fi
fi

echo -e "${YELLOW}[5/6] Installing dependencies...${NC}"
echo -e "${CYAN}  This may take a few minutes...${NC}"

REQ_FILE="$SCRIPT_DIR/TVNet_code/requirements.txt"
if [ -f "$REQ_FILE" ]; then
    # If GPU detected, offer to install CUDA-enabled PyTorch by default (cu118 recommended)
    if [ "$GPU_DETECTED" -eq 1 ] && { [ -z "$SKIP_CUDA" ] || [ "$SKIP_CUDA" = "0" ]; }; then
        read -p "Detected NVIDIA GPU. Install CUDA-enabled PyTorch (cu118) now? [Y/n]: " yn
        yn=${yn:-Y}
        if [[ "$yn" =~ ^[Yy] ]]; then
            echo -e "${CYAN}  Installing CUDA-enabled PyTorch (cu118)...${NC}"
            $PYTHON_CMD -m pip install --index-url https://download.pytorch.org/whl/cu118 torch --quiet || true
        else
            echo -e "${YELLOW}  Skipping CUDA-enabled torch install; installing CPU/requirements instead.${NC}"
        fi
    fi
    $PYTHON_CMD -m pip install -r "$REQ_FILE" --quiet
    echo -e "${GREEN}  ✓ All dependencies installed${NC}"
else
    echo -e "${CYAN}  Installing packages individually...${NC}"
    PACKAGES=("torch" "numpy" "pandas" "scikit-learn" "matplotlib" "scipy" "tqdm" "sktime" "patool")
    for pkg in "${PACKAGES[@]}"; do
        echo -e "${WHITE}    - Installing $pkg...${NC}"
        # If GPU detected and package is torch, prefer CUDA-enabled wheel (cu118), unless SKIP_CUDA set
        if [ "$pkg" = "torch" ] && [ "$GPU_DETECTED" -eq 1 ] && { [ -z "$SKIP_CUDA" ] || [ "$SKIP_CUDA" = "0" ]; }; then
            echo -e "${CYAN}    Installing CUDA-enabled torch (cu118)...${NC}"
            $PYTHON_CMD -m pip install --index-url https://download.pytorch.org/whl/cu118 torch --quiet || $PYTHON_CMD -m pip install torch --quiet
        else
            $PYTHON_CMD -m pip install "$pkg" --quiet
        fi
    done
    echo -e "${GREEN}  ✓ All packages installed${NC}"
fi

echo ""
echo -e "${YELLOW}[6/6] Running TVNet model...${NC}"
echo -e "${CYAN}  Configuration:${NC}"
echo -e "${WHITE}    Dataset:       $DATASET${NC}"
echo -e "${WHITE}    Train Epochs:  $TRAIN_EPOCHS${NC}"
echo -e "${WHITE}    Batch Size:    $BATCH_SIZE${NC}"
echo -e "${WHITE}    Features:      $FEATURES${NC}"
echo -e "${WHITE}    Seq Length:    $SEQ_LEN${NC}"
echo -e "${WHITE}    Pred Length:   $PRED_LEN${NC}"
echo ""

DATA_PATH="$DATASET.csv"
ROOT_PATH="$SCRIPT_DIR/TVNet_code/dataset"

# Change to TVNet_code directory to ensure proper imports
cd "$SCRIPT_DIR/TVNet_code"

echo -e "${GREEN}  Starting training...${NC}"
echo -e "${YELLOW}  (This will take some time. Check terminal for progress)${NC}"
echo ""

$PYTHON_CMD run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --model_id full_run \
    --model TVNet \
    --data "$DATASET" \
    --root_path "$ROOT_PATH" \
    --data_path "$DATA_PATH" \
    --features "$FEATURES" \
    --seq_len "$SEQ_LEN" \
    --label_len 48 \
    --pred_len "$PRED_LEN" \
    --e_layers 2 \
    --d_layers 1 \
    --enc_in 7 \
    --dec_in 7 \
    --c_out 7 \
    --c_in 1 \
    --d_model 64 \
    --d_ff 128 \
    --batch_size "$BATCH_SIZE" \
    --learning_rate 0.0001 \
    --train_epochs "$TRAIN_EPOCHS" \
    --patience 3

if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}============================================${NC}"
    echo -e "${GREEN}  ✓ Training completed successfully!${NC}"
    echo -e "${GREEN}============================================${NC}"
    echo ""
    echo -e "${CYAN}Results saved in:${NC}"
    echo -e "${WHITE}  - Checkpoints: TVNet_code/checkpoints/${NC}"
    echo -e "${WHITE}  - Test Results: TVNet_code/test_results/${NC}"
else
    echo ""
    echo -e "${RED}============================================${NC}"
    echo -e "${RED}  ✗ Training failed!${NC}"
    echo -e "${RED}============================================${NC}"
    echo -e "${YELLOW}Check the error messages above.${NC}"
    exit 1
fi
