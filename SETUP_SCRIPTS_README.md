# TVNet - One-Click Setup and Run Scripts

This directory contains automated scripts to set up and run TVNet on a fresh PC with **zero manual configuration**.

## 📋 What These Scripts Do

1. ✅ Check if Python is installed
2. ✅ Create a virtual environment
3. ✅ Install all required dependencies (torch, numpy, pandas, etc.)
4. ✅ Run the TVNet model with your chosen configuration
5. ✅ Save results to checkpoints and test_results directories

## 🚀 Quick Start

### For Windows (PowerShell)

```powershell
# Clone the repository
git clone https://github.com/AmRitJain0442/CV-Net-fixed-.git
cd CV-Net-fixed-

# Run with default settings (ETTh1 dataset, 10 epochs)
.\setup_and_run.ps1

# Or customize the parameters
.\setup_and_run.ps1 -DataSet "ETTh2" -TrainEpochs 20 -BatchSize 64 -Features "M"
```

### For Linux/Mac (Bash)

```bash
# Clone the repository
git clone https://github.com/AmRitJain0442/CV-Net-fixed-.git
cd CV-Net-fixed-

# Make the script executable
chmod +x setup_and_run.sh

# Run with default settings (ETTh1 dataset, 10 epochs)
./setup_and_run.sh

# Or customize the parameters
./setup_and_run.sh ETTh2 20 64 M 96 96
```

## 🎛️ Parameters

### PowerShell Script (setup_and_run.ps1)

| Parameter      | Default | Description                                 |
| -------------- | ------- | ------------------------------------------- |
| `-DataSet`     | ETTh1   | Dataset to use (ETTh1, ETTh2, ETTm1, ETTm2) |
| `-TrainEpochs` | 10      | Number of training epochs                   |
| `-BatchSize`   | 32      | Batch size for training                     |
| `-Features`    | S       | Forecasting features (S, M, or MS)          |
| `-SeqLen`      | 96      | Input sequence length                       |
| `-PredLen`     | 96      | Prediction sequence length                  |

### Bash Script (setup_and_run.sh)

Arguments are positional:

```bash
./setup_and_run.sh [DATASET] [TRAIN_EPOCHS] [BATCH_SIZE] [FEATURES] [SEQ_LEN] [PRED_LEN]
```

**Examples:**

```bash
./setup_and_run.sh ETTh1 10 32 S 96 96
./setup_and_run.sh ETTm2 5 64 M 192 192
```

## 📦 Available Datasets

The following datasets are included in `TVNet_code/dataset/`:

- **ETTh1.csv** - Electricity Transformer Temperature (Hourly)
- **ETTh2.csv** - Electricity Transformer Temperature (Hourly)
- **ETTm1.csv** - Electricity Transformer Temperature (15-minute)
- **ETTm2.csv** - Electricity Transformer Temperature (15-minute)

## 🔍 Feature Types

- **S** (Univariate) - Single variable prediction
- **M** (Multivariate) - Multiple variables predict multiple variables
- **MS** (Multivariate to Univariate) - Multiple variables predict single variable

## 📁 Output Locations

After training completes, you'll find:

- **Model checkpoints**: `TVNet_code/checkpoints/`
- **Test results & visualizations**: `TVNet_code/test_results/`

## ⚙️ Requirements

- **Python 3.8+** (the script will check for you)
- **Internet connection** (for downloading dependencies)
- **~2GB free disk space** (for packages and model checkpoints)

## 🔧 Troubleshooting

### Python not found

- **Windows**: Install from [python.org](https://www.python.org/downloads/) and ensure "Add to PATH" is checked
- **Linux**: `sudo apt install python3 python3-venv python3-pip`
- **Mac**: `brew install python3`

### Permission denied (Linux/Mac)

```bash
chmod +x setup_and_run.sh
```

### Script execution policy error (Windows)

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Dependencies fail to install

The script will automatically retry. If issues persist:

```powershell
# Windows
.\.venv\Scripts\Activate.ps1
python -m pip install -r TVNet_code\requirements.txt

# Linux/Mac
source .venv/bin/activate
python -m pip install -r TVNet_code/requirements.txt
```

## 📚 Manual Setup (Alternative)

If you prefer manual setup, see:

- `TVNet_code/QUICKSTART.md` - Detailed quickstart guide
- `TVNet_code/requirements.txt` - List of dependencies
- `TVNet_code/setup.ps1` - Windows setup only (no training)

## 🎯 Example Use Cases

### Quick test (2 epochs)

```powershell
.\setup_and_run.ps1 -TrainEpochs 2
```

### Full training run

```powershell
.\setup_and_run.ps1 -TrainEpochs 50 -BatchSize 64
```

### Different dataset

```powershell
.\setup_and_run.ps1 -DataSet "ETTm1" -Features "M"
```

### Long-term forecasting

```powershell
.\setup_and_run.ps1 -SeqLen 336 -PredLen 720
```

## 📝 Notes

- First run will take longer (downloading packages)
- Training time depends on your CPU/GPU
- The virtual environment (`.venv`) is reused on subsequent runs
- GPU will be used automatically if CUDA is available

## 🆘 Support

For issues or questions:

1. Check `TVNet_code/QUICKSTART.md`
2. Review error messages in the terminal
3. Open an issue on GitHub

---

**Happy forecasting! 📈**
