# 📊 Logging and Visualization Features

## Overview

TVNet now includes comprehensive logging and visualization features that automatically:
- ✅ **Log all console output** to timestamped log files
- ✅ **Create training plots** (loss curves, learning rate, overfitting indicators)
- ✅ **Save checkpoints** with metadata after every epoch
- ✅ **Resume from interruptions** - all data saved after each epoch
- ✅ **Track test metrics** with detailed reporting

## 📁 Output Structure

After running a training session, you'll find:

```
TVNet_code/
├── checkpoints/
│   └── [setting_name]/
│       ├── checkpoint.pth                    # Best model weights
│       ├── logs/
│       │   ├── [setting]_[timestamp].log    # Complete console log
│       │   ├── [setting]_[timestamp]_history.json          # Training history
│       │   └── [setting]_[timestamp]_checkpoint_info.json  # Checkpoint metadata
│       └── plots/
│           └── [setting]_[timestamp]_training.png          # Training curves
├── test_results/
│   └── [setting_name]/
│       └── *.pdf                            # Prediction visualizations
└── results/
    └── [setting_name]/
        ├── metrics.npy                      # Test metrics array
        ├── pred.npy                         # Predictions
        └── true.npy                         # Ground truth
```

## 📈 Training Plots

Automatically generated plots include:

### 1. **Loss Curves**
- Training loss (blue line)
- Validation loss (red line)
- Shows convergence and overfitting

### 2. **Learning Rate Schedule**
- Tracks learning rate changes over epochs
- Helps debug learning rate policies

### 3. **Overfitting Indicator**
- Plots (Validation Loss - Training Loss)
- Positive values indicate overfitting
- Higher values = more overfit

### 4. **Test Metrics Bar Chart**
- MSE, MAE, RMSE, MAPE, MSPE
- Easy comparison of metrics

## 📝 Log Files

### Console Log (`*.log`)
Contains timestamped entries of:
- Training progress (loss per iteration)
- Epoch summaries
- Validation results
- Speed/time estimates
- Early stopping information
- Final test metrics

Example:
```
2025-10-27 14:30:15 - INFO - ================================================================================
2025-10-27 14:30:15 - INFO - Run ID: 20251027_143015
2025-10-27 14:30:15 - INFO - Setting: long_term_forecast_test_run_TVNet_ETTh1...
2025-10-27 14:30:20 - INFO - Epoch: 1 | Train Loss: 0.4523156 | Val Loss: 0.4231890 | LR: 0.0001000
2025-10-27 14:30:25 - INFO - Epoch: 2 | Train Loss: 0.3892145 | Val Loss: 0.3956721 | LR: 0.0000500
...
```

### Training History (`*_history.json`)
JSON file with:
```json
{
  "train_loss": [0.452, 0.389, 0.321, ...],
  "val_loss": [0.423, 0.395, 0.367, ...],
  "epochs": [1, 2, 3, ...],
  "learning_rates": [0.0001, 0.00005, ...],
  "test_metrics": {
    "MSE": 0.3456,
    "MAE": 0.4123,
    "RMSE": 0.5879,
    "MAPE": 0.2341,
    "MSPE": 0.1876
  }
}
```

### Checkpoint Info (`*_checkpoint_info.json`)
Metadata for each saved checkpoint:
```json
{
  "run_id": "20251027_143015",
  "setting_name": "long_term_forecast_test_run_TVNet_ETTh1...",
  "checkpoint_path": "./checkpoints/[setting]/checkpoint.pth",
  "epoch": 8,
  "metrics": {
    "train_loss": 0.3214,
    "val_loss": 0.3156,
    "test_loss": 0.3289
  },
  "timestamp": "2025-10-27 14:35:42"
}
```

## 🔄 Interruption Recovery

If training is interrupted:

1. **Logs are saved** after every epoch
2. **History is saved** after every epoch
3. **Best checkpoint** is always available
4. **Plots** can be regenerated from history file

### To Resume Training:
The logger automatically saves progress, but to truly resume training from a checkpoint, you would need to:
1. Load the checkpoint: `model.load_state_dict(torch.load('checkpoint.pth'))`
2. Check `*_checkpoint_info.json` for the last completed epoch
3. Restart training from that epoch

## 🎨 Plot Examples

Training plots are saved as high-resolution PNG files (150 DPI) and include:
- Clean, professional styling
- Grid lines for readability
- Legends and labels
- Value annotations on bar charts

## 📊 Test Metrics Logged

All standard time-series forecasting metrics:
- **MSE** (Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **MAPE** (Mean Absolute Percentage Error)
- **MSPE** (Mean Squared Percentage Error)
- **DTW** (Dynamic Time Warping) - optional

## 💡 Usage Tips

### View Logs in Real-Time
```bash
# Linux/Mac
tail -f checkpoints/[setting]/logs/*.log

# Windows PowerShell
Get-Content checkpoints\[setting]\logs\*.log -Wait -Tail 50
```

### Compare Multiple Runs
All runs are timestamped, so you can:
1. Keep multiple log files for comparison
2. Load history JSON files to compare metrics
3. Review plots side-by-side

### Extract Specific Metrics
```python
import json

# Load training history
with open('checkpoints/[setting]/logs/[run]_history.json') as f:
    history = json.load(f)

# Get best epoch
best_epoch = history['epochs'][history['val_loss'].index(min(history['val_loss']))]
print(f"Best epoch: {best_epoch}")
print(f"Best val loss: {min(history['val_loss'])}")
```

## 🔍 Debugging with Logs

The logs help you:
- **Track training speed** - see seconds/iteration
- **Estimate completion time** - calculates remaining time
- **Identify overfitting** - compare train vs val loss
- **Monitor learning rate** - verify LR schedule
- **Check early stopping** - see when and why it triggered

## 🚀 No Configuration Needed!

Logging is **automatic** and requires no code changes. Just run your training as normal:

```bash
python run.py --task_name long_term_forecast --is_training 1 [other args...]
```

Everything is logged automatically!

---

**Happy training! 📈**
