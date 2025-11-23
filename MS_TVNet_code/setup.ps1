# MS-TVNet Setup Script
# This script will set up your Python environment and install all required packages

Write-Host "Setting up MS-TVNet environment..." -ForegroundColor Green

# Check if virtual environment exists
if (-Not (Test-Path "..\.venv")) {
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    python -m venv ..\.venv
} else {
    Write-Host "Virtual environment already exists." -ForegroundColor Cyan
}

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Yellow
& ..\..\.venv\Scripts\Activate.ps1

# Upgrade pip
Write-Host "Upgrading pip..." -ForegroundColor Yellow
python -m pip install --upgrade pip

# Install requirements
Write-Host "Installing required packages..." -ForegroundColor Yellow
python -m pip install -r requirements.txt

Write-Host "`nSetup complete! You can now run the model." -ForegroundColor Green
Write-Host "To train the model, run:" -ForegroundColor Cyan
Write-Host "python run.py --task_name long_term_forecast --is_training 1 --model_id test_run --model MS-TVNet --data ETTh1 --root_path ./dataset --data_path ETTh1.csv --features S --seq_len 96 --label_len 48 --pred_len 96 --e_layers 2 --d_layers 1 --d_model 64 --d_ff 128 --batch_size 32 --train_epochs 10" -ForegroundColor White
