# TVNet

This repository contains TVNet and MS-TVNet time-series forecasting code and example datasets.

## One-Click Setup (Recommended for New Machines)

**For a completely fresh PC, use the automated setup scripts:**

### Windows (PowerShell)

```powershell
git clone https://github.com/AmRitJain0442/CV-Net-fixed-.git
cd CV-Net-fixed-
.\setup_and_run.ps1
```

### Linux/Mac (Bash)

```bash
git clone https://github.com/AmRitJain0442/CV-Net-fixed-.git
cd CV-Net-fixed-
chmod +x setup_and_run.sh
./setup_and_run.sh
```

These scripts will automatically:

- ✅ Check Python installation
- ✅ Create virtual environment
- ✅ Install all dependencies
- ✅ Run the model training

**📖 For detailed script documentation, see [`SETUP_SCRIPTS_README.md`](SETUP_SCRIPTS_README.md)**

---

## 🔧 Quick Fix: If You Get "ModuleNotFoundError"

If you see errors like `ModuleNotFoundError: No module named 'torch'`, just run:

**Windows:**

```cmd
install_packages.bat
```

**Linux/Mac:**

```bash
chmod +x install_packages.sh
./install_packages.sh
```

This will install all required packages without setting up a full virtual environment.

---

## Contents

- `TVNet_code/` — main TVNet implementation, dataset examples, and training scripts
- `MS_TVNet_code/` — MS-TVNet implementation and supporting files
- `setup_and_run.ps1` — Windows one-click setup & run script
- `setup_and_run.sh` — Linux/Mac one-click setup & run script

## Manual Quick Start

1. Open a PowerShell terminal and change to the code folder:

```powershell
cd c:\Users\amrit\Desktop\ml-models\TVNet\TVNet_code
```

2. Run the setup script to create a virtual environment and install dependencies:

```powershell
.\setup.ps1
```

3. Run a quick training test (2 epochs):

```powershell
python run.py --task_name long_term_forecast --is_training 1 --model_id test_run --model TVNet --data ETTh1 --root_path ./dataset --data_path ETTh1.csv --features S --seq_len 96 --label_len 48 --pred_len 96 --train_epochs 2
```

## Where to look for results

- Model checkpoints: `TVNet_code/checkpoints/`
- Test results and visualizations: `TVNet_code/test_results/`

## More documentation

See `TVNet_code/QUICKSTART.md` for a full quickstart and examples. If you're using the MS-TVNet code, check `MS_TVNet_code/QUICKSTART.md`.

For automated setup scripts, see [`SETUP_SCRIPTS_README.md`](SETUP_SCRIPTS_README.md).

## GPU / CUDA notes

If your machine has an NVIDIA GPU and drivers installed, the setup scripts now try to detect `nvidia-smi` and offer to install a CUDA-enabled build of PyTorch (cu118) automatically.

How to test GPU from the workspace:

1. Activate your virtual environment (or use the `.venv` created by the scripts):

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / Mac
source .venv/bin/activate
```

2. Run the quick GPU smoke test:

```bash
python TVNet_code/gpu_test.py
```

Expected outputs:
- `cuda available: True` and a device name if CUDA + drivers are present and compatible with the installed PyTorch.
- If CUDA is not available on this machine, the script will print `No CUDA-capable device detected.` and the code will continue to run on CPU.

If automatic installation of the CUDA-enabled PyTorch wheel fails, install the correct PyTorch build for your CUDA driver following the official instructions at https://pytorch.org/get-started/locally/ (choose your OS, package manager and CUDA version). The setup scripts will fall back to the CPU build if you decline or if the CUDA wheel installation fails.

## Repository

Remote origin: `https://github.com/AmRitJain0442/CV-Net-fixed-.git`
