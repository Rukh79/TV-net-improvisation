# TVNet - Quick Start Guide

## Setup (First Time Only)

### Option 1: Using the setup script (Easiest)

```powershell
cd TVNet_code
.\setup.ps1
```

### Option 2: Manual setup

```powershell
cd TVNet_code

# Create virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install all packages at once
pip install -r requirements.txt
```

## Running the Model

### Quick Test Run (2 epochs)

```powershell
python run.py --task_name long_term_forecast --is_training 1 --model_id test_run --model TVNet --data ETTh1 --root_path ./dataset --data_path ETTh1.csv --features S --seq_len 96 --label_len 48 --pred_len 96 --e_layers 2 --d_layers 1 --d_model 64 --d_ff 128 --batch_size 32 --train_epochs 2
```

### Full Training Run (10 epochs)

```powershell
python run.py --task_name long_term_forecast --is_training 1 --model_id full_run --model TVNet --data ETTh1 --root_path ./dataset --data_path ETTh1.csv --features S --seq_len 96 --label_len 48 --pred_len 96 --e_layers 2 --d_layers 1 --d_model 64 --d_ff 128 --batch_size 32 --train_epochs 10
```

### Test Only (No Training)

```powershell
python run.py --task_name long_term_forecast --is_training 0 --model_id test_run --model TVNet --data ETTh1 --root_path ./dataset --data_path ETTh1.csv --features S --seq_len 96 --label_len 48 --pred_len 96 --e_layers 2 --d_layers 1 --d_model 64 --d_ff 128 --batch_size 32
```

## Available Datasets

- ETTh1.csv (Hourly)
- ETTh2.csv (Hourly)
- ETTm1.csv (15-minute)
- ETTm2.csv (15-minute)

## Key Parameters

- `--data`: Dataset name (ETTh1, ETTh2, ETTm1, ETTm2)
- `--features`: S (univariate), M (multivariate), MS (multivariate to univariate)
- `--seq_len`: Input sequence length (default: 96)
- `--pred_len`: Prediction length (default: 96)
- `--train_epochs`: Number of training epochs
- `--batch_size`: Batch size for training
- `--learning_rate`: Learning rate (default: 0.0001)

## Output

- Trained models saved in: `./checkpoints/`
- Test results saved in: `./test_results/`
- Visualizations saved in: `./test_results/`

## Required Packages

All packages are listed in `requirements.txt`:

- torch
- numpy
- pandas
- scikit-learn
- matplotlib
- scipy
- tqdm
- sktime
- patool
