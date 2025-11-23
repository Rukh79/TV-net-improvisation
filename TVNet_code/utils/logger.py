"""
Enhanced Logging Utility for TVNet
Logs all console output to file and creates training plots
"""
import os
import sys
import logging
from datetime import datetime
import matplotlib.pyplot as plt
import json
import pickle


class RunLogger:
    """Logger that captures all output and creates plots"""
    
    def __init__(self, log_dir, setting_name):
        """
        Initialize logger
        Args:
            log_dir: Directory to save logs
            setting_name: Name of the experiment setting
        """
        self.log_dir = log_dir
        self.setting_name = setting_name
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create directories
        self.log_path = os.path.join(log_dir, 'logs')
        self.plot_path = os.path.join(log_dir, 'plots')
        os.makedirs(self.log_path, exist_ok=True)
        os.makedirs(self.plot_path, exist_ok=True)
        
        # Setup file handler
        self.log_file = os.path.join(self.log_path, f'{setting_name}_{self.run_id}.log')
        
        # Setup logging
        self.logger = logging.getLogger(setting_name)
        self.logger.setLevel(logging.INFO)
        
        # File handler
        file_handler = logging.FileHandler(self.log_file, mode='a')
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_formatter)
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_formatter = logging.Formatter('%(message)s')
        console_handler.setFormatter(console_formatter)
        
        # Add handlers
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'epochs': [],
            'learning_rates': [],
            'test_metrics': {}
        }
        
        self.logger.info(f"="*80)
        self.logger.info(f"Run ID: {self.run_id}")
        self.logger.info(f"Setting: {setting_name}")
        self.logger.info(f"Log file: {self.log_file}")
        self.logger.info(f"="*80)
    
    def info(self, message):
        """Log info message"""
        self.logger.info(message)
    
    def warning(self, message):
        """Log warning message"""
        self.logger.warning(message)
    
    def error(self, message):
        """Log error message"""
        self.logger.error(message)
    
    def log_epoch(self, epoch, train_loss, val_loss, lr):
        """Log epoch results"""
        # Convert numpy types to native Python types for JSON serialization
        self.history['epochs'].append(int(epoch))
        self.history['train_loss'].append(float(train_loss))
        self.history['val_loss'].append(float(val_loss))
        self.history['learning_rates'].append(float(lr))
        
        self.info(f"Epoch: {epoch} | Train Loss: {train_loss:.7f} | Val Loss: {val_loss:.7f} | LR: {lr:.7f}")
        
        # Save history after each epoch (for recovery)
        self.save_history()
    
    def log_test_metrics(self, metrics):
        """Log test metrics"""
        # Convert numpy types to native Python types for JSON serialization
        self.history['test_metrics'] = {k: float(v) if hasattr(v, 'item') else v for k, v in metrics.items()}
        self.info(f"\nTest Metrics:")
        for key, value in metrics.items():
            self.info(f"  {key}: {value}")
        self.save_history()
    
    def save_history(self):
        """Save training history to file"""
        history_file = os.path.join(self.log_path, f'{self.setting_name}_{self.run_id}_history.json')
        with open(history_file, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def plot_training_curves(self):
        """Create training curve plots"""
        if len(self.history['epochs']) == 0:
            self.warning("No training data to plot")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss curves
        axes[0, 0].plot(self.history['epochs'], self.history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        axes[0, 0].plot(self.history['epochs'], self.history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        axes[0, 0].set_xlabel('Epoch', fontsize=12)
        axes[0, 0].set_ylabel('Loss', fontsize=12)
        axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0, 0].legend(fontsize=10)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Learning rate
        axes[0, 1].plot(self.history['epochs'], self.history['learning_rates'], 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Epoch', fontsize=12)
        axes[0, 1].set_ylabel('Learning Rate', fontsize=12)
        axes[0, 1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Loss difference (overfitting indicator)
        if len(self.history['train_loss']) > 0:
            loss_diff = [v - t for t, v in zip(self.history['train_loss'], self.history['val_loss'])]
            axes[1, 0].plot(self.history['epochs'], loss_diff, 'm-', linewidth=2)
            axes[1, 0].axhline(y=0, color='k', linestyle='--', alpha=0.3)
            axes[1, 0].set_xlabel('Epoch', fontsize=12)
            axes[1, 0].set_ylabel('Val Loss - Train Loss', fontsize=12)
            axes[1, 0].set_title('Overfitting Indicator (Higher = More Overfit)', fontsize=14, fontweight='bold')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Test metrics (if available)
        if self.history['test_metrics']:
            metrics_names = list(self.history['test_metrics'].keys())
            metrics_values = list(self.history['test_metrics'].values())
            
            axes[1, 1].barh(metrics_names, metrics_values, color='skyblue', edgecolor='navy')
            axes[1, 1].set_xlabel('Value', fontsize=12)
            axes[1, 1].set_title('Test Metrics', fontsize=14, fontweight='bold')
            axes[1, 1].grid(True, alpha=0.3, axis='x')
            
            # Add value labels on bars
            for i, v in enumerate(metrics_values):
                axes[1, 1].text(v, i, f' {v:.4f}', va='center', fontsize=10)
        else:
            axes[1, 1].text(0.5, 0.5, 'No test metrics yet', 
                           ha='center', va='center', fontsize=12, transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Test Metrics', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        # Save plot
        plot_file = os.path.join(self.plot_path, f'{self.setting_name}_{self.run_id}_training.png')
        plt.savefig(plot_file, dpi=150, bbox_inches='tight')
        self.info(f"\nTraining plot saved to: {plot_file}")
        plt.close()
    
    def save_checkpoint_info(self, checkpoint_path, epoch, metrics):
        """Save checkpoint information"""
        # Convert numpy types to native Python types for JSON serialization
        checkpoint_info = {
            'run_id': self.run_id,
            'setting_name': self.setting_name,
            'checkpoint_path': checkpoint_path,
            'epoch': int(epoch),
            'metrics': {k: float(v) if hasattr(v, 'item') else v for k, v in metrics.items()},
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        info_file = os.path.join(self.log_path, f'{self.setting_name}_{self.run_id}_checkpoint_info.json')
        with open(info_file, 'w') as f:
            json.dump(checkpoint_info, f, indent=2)
        
        self.info(f"\nCheckpoint saved at epoch {epoch}")
        self.info(f"Checkpoint path: {checkpoint_path}")
    
    def finalize(self):
        """Finalize logging and create final plots"""
        self.info(f"\n{'='*80}")
        self.info(f"Run completed: {self.run_id}")
        self.info(f"Total epochs: {len(self.history['epochs'])}")
        
        if self.history['train_loss']:
            self.info(f"Final train loss: {self.history['train_loss'][-1]:.7f}")
            self.info(f"Final val loss: {self.history['val_loss'][-1]:.7f}")
            self.info(f"Best val loss: {min(self.history['val_loss']):.7f} at epoch {self.history['epochs'][self.history['val_loss'].index(min(self.history['val_loss']))]}")
        
        self.info(f"{'='*80}\n")
        
        # Create final plots
        self.plot_training_curves()
        
        # Save final history
        self.save_history()


def get_logger(log_dir, setting_name):
    """
    Get or create logger for a run
    
    Args:
        log_dir: Directory to save logs
        setting_name: Name of the experiment setting
    
    Returns:
        RunLogger instance
    """
    return RunLogger(log_dir, setting_name)
