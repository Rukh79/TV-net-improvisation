<#
.SYNOPSIS
    TVNet Complete Setup and Run Script
.DESCRIPTION
    This script will set up everything from scratch and run the TVNet model
.PARAMETER DataSet
    Dataset to use (ETTh1, ETTh2, ETTm1, ETTm2). Default: ETTh1
.PARAMETER TrainEpochs
    Number of training epochs. Default: 10
.PARAMETER BatchSize
    Batch size for training. Default: 32
.PARAMETER Features
    Forecasting features (S, M, MS). Default: S
.PARAMETER SeqLen
    Input sequence length. Default: 96
.PARAMETER PredLen
    Prediction sequence length. Default: 96
#>

param(
    [string]$DataSet = "ETTh1",
    [int]$TrainEpochs = 10,
    [int]$BatchSize = 32,
    [string]$Features = "S",
    [int]$SeqLen = 96,
    [int]$PredLen = 96
)

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "   TVNet Complete Setup and Run Script     " -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Get script directory
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "[1/6] Checking Python installation..." -ForegroundColor Yellow
$pythonCheck = Get-Command python -ErrorAction SilentlyContinue
if ($pythonCheck)
{
    $pythonVersion = python --version 2>&1
    Write-Host "  Found: $pythonVersion" -ForegroundColor Green
}
else
{
    Write-Host "  Python not found! Please install Python 3.8 or higher." -ForegroundColor Red
    Write-Host "  Download from: https://www.python.org/downloads/" -ForegroundColor Yellow
    exit 1
}

Write-Host ""
Write-Host "[2/6] Setting up virtual environment..." -ForegroundColor Yellow
if (-Not (Test-Path ".venv"))
{
    Write-Host "  Creating new virtual environment..." -ForegroundColor Cyan
    python -m venv .venv
    if ($LASTEXITCODE -ne 0)
    {
        Write-Host "  Failed to create virtual environment!" -ForegroundColor Red
        exit 1
    }
    Write-Host "  Virtual environment created" -ForegroundColor Green
}
else
{
    Write-Host "  Virtual environment already exists" -ForegroundColor Green
}

Write-Host ""
Write-Host "[3/6] Activating virtual environment..." -ForegroundColor Yellow
$activateScript = Join-Path $ScriptDir ".venv\Scripts\Activate.ps1"
if (Test-Path $activateScript)
{
    & $activateScript
    Write-Host "  Virtual environment activated" -ForegroundColor Green
}
else
{
    Write-Host "  Activation script not found, continuing..." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "[4/6] Upgrading pip..." -ForegroundColor Yellow
$pipUpgrade = python -m pip install --upgrade pip 2>&1
if ($LASTEXITCODE -eq 0)
{
    Write-Host "  pip upgraded" -ForegroundColor Green
}
else
{
    Write-Host "  pip upgrade had issues, continuing anyway..." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "[GPU Detection] Checking for NVIDIA GPU (nvidia-smi)..." -ForegroundColor Yellow
$gpuDetected = $false
# Respect SKIP_CUDA environment variable to force CPU-only installation
if ($env:SKIP_CUDA -and $env:SKIP_CUDA -ne '0') {
    Write-Host "  SKIP_CUDA is set; skipping CUDA detection and CUDA wheel installs." -ForegroundColor Yellow
    $gpuDetected = $false
} else {
    try {
        $nvsmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
        if ($nvsmi) {
            Write-Host "  NVIDIA driver found (nvidia-smi available)." -ForegroundColor Green
            $gpuDetected = $true
            try { $gpuInfo = & nvidia-smi --query-gpu=gpu_name,driver_version --format=csv,noheader } catch { $gpuInfo = $null }
            if ($gpuInfo) { Write-Host "  GPU info: $gpuInfo" -ForegroundColor Gray }
        } else {
            Write-Host "  No nvidia-smi found. Will default to CPU install unless you choose a CUDA build." -ForegroundColor Yellow
        }
    } catch {
        Write-Host "  GPU detection had an unexpected error, continuing with CPU defaults." -ForegroundColor Yellow
    }
}

Write-Host "[5/6] Installing dependencies..." -ForegroundColor Yellow
Write-Host "  This may take a few minutes..." -ForegroundColor Cyan

# Check if requirements.txt exists in TVNet_code
$reqFile = Join-Path $ScriptDir "TVNet_code\requirements.txt"
if (Test-Path $reqFile)
{
    Write-Host "  Installing from requirements.txt..." -ForegroundColor Cyan
    # If GPU detected, ask user whether to try CUDA-enabled torch (cu118)
    if ($gpuDetected) {
        $ans = Read-Host "Detected NVIDIA GPU. Install CUDA-enabled PyTorch (cu118) now? [Y/n]"
        if ([string]::IsNullOrWhiteSpace($ans)) { $ans = "Y" }
        if ($ans -match '^[Yy]') {
            Write-Host "  Installing CUDA-enabled PyTorch (cu118)..." -ForegroundColor Cyan
            python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch 2>&1 | Out-Null
            if ($LASTEXITCODE -ne 0) {
                Write-Host "  CUDA-enabled torch install failed, will continue with requirements.txt (may install CPU build)." -ForegroundColor Yellow
            }
        } else {
            Write-Host "  Skipping CUDA-enabled torch install; installing CPU/requirements instead." -ForegroundColor Yellow
        }
    }
    $installResult = python -m pip install -r "$reqFile" 2>&1
    if ($LASTEXITCODE -ne 0)
    {
        Write-Host "  Some packages failed, trying individually..." -ForegroundColor Yellow
        $packages = @("torch", "numpy", "pandas", "scikit-learn", "matplotlib", "scipy", "tqdm", "sktime", "patool")
        foreach ($pkg in $packages)
        {
            Write-Host "    - Installing $pkg..." -ForegroundColor Gray
            python -m pip install $pkg 2>&1 | Out-Null
        }
    }
    Write-Host "  All dependencies installed" -ForegroundColor Green
}
else
{
    Write-Host "  Installing packages individually..." -ForegroundColor Cyan
    $packages = @("torch", "numpy", "pandas", "scikit-learn", "matplotlib", "scipy", "tqdm", "sktime", "patool")
    foreach ($pkg in $packages)
    {
        Write-Host "    - Installing $pkg..." -ForegroundColor Gray
        if ($gpuDetected -and $pkg -eq 'torch') {
            Write-Host "    Attempting CUDA-enabled torch (cu118) for Windows..." -ForegroundColor Cyan
            python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch 2>&1 | Out-Null
            if ($LASTEXITCODE -ne 0) {
                Write-Host "    CUDA torch install failed; installing cpu torch..." -ForegroundColor Yellow
                python -m pip install torch 2>&1 | Out-Null
            }
        } else {
            python -m pip install $pkg 2>&1 | Out-Null
        }
    }
    Write-Host "  All packages installed" -ForegroundColor Green
}

Write-Host ""
Write-Host "[6/6] Running TVNet model..." -ForegroundColor Yellow
Write-Host "  Configuration:" -ForegroundColor Cyan
Write-Host "    Dataset:       $DataSet" -ForegroundColor White
Write-Host "    Train Epochs:  $TrainEpochs" -ForegroundColor White
Write-Host "    Batch Size:    $BatchSize" -ForegroundColor White
Write-Host "    Features:      $Features" -ForegroundColor White
Write-Host "    Seq Length:    $SeqLen" -ForegroundColor White
Write-Host "    Pred Length:   $PredLen" -ForegroundColor White
Write-Host ""

$dataPath = "$DataSet.csv"
$rootPath = Join-Path $ScriptDir "TVNet_code\dataset"

# Change to TVNet_code directory to ensure proper imports
$tvnetCodeDir = Join-Path $ScriptDir "TVNet_code"
Set-Location $tvnetCodeDir

Write-Host "  Starting training..." -ForegroundColor Green
Write-Host "  (This will take some time. Check terminal for progress)" -ForegroundColor Yellow
Write-Host ""

$pythonArgs = @(
    "run.py",
    "--task_name", "long_term_forecast",
    "--is_training", "1",
    "--model_id", "full_run",
    "--model", "TVNet",
    "--data", "$DataSet",
    "--root_path", "$rootPath",
    "--data_path", "$dataPath",
    "--features", "$Features",
    "--seq_len", "$SeqLen",
    "--label_len", "48",
    "--pred_len", "$PredLen",
    "--e_layers", "2",
    "--d_layers", "1",
    "--enc_in", "7",
    "--dec_in", "7",
    "--c_out", "7",
    "--c_in", "1",
    "--d_model", "64",
    "--d_ff", "128",
    "--batch_size", "$BatchSize",
    "--learning_rate", "0.0001",
    "--train_epochs", "$TrainEpochs",
    "--patience", "3"
)

& python $pythonArgs

if ($LASTEXITCODE -eq 0)
{
    Write-Host ""
    Write-Host "============================================" -ForegroundColor Green
    Write-Host "  Training completed successfully!" -ForegroundColor Green
    Write-Host "============================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "Results saved in:" -ForegroundColor Cyan
    Write-Host "  - Checkpoints: TVNet_code/checkpoints/" -ForegroundColor White
    Write-Host "  - Test Results: TVNet_code/test_results/" -ForegroundColor White
}
else
{
    Write-Host ""
    Write-Host "============================================" -ForegroundColor Red
    Write-Host "  Training failed!" -ForegroundColor Red
    Write-Host "============================================" -ForegroundColor Red
    Write-Host "Check the error messages above." -ForegroundColor Yellow
    exit 1
}
