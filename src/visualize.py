"""
Visualization Module
Creates plots for signal analysis, training progress, and evaluation results.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import os


class SpectrumVisualizer:
    """Visualization utilities for spectrum classification."""
    
    def __init__(self, output_dir: str = 'outputs'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        plt.style.use('seaborn-v0_8-whitegrid')
    
    def plot_time_domain_signal(self, signal: np.ndarray, 
                                title: str = 'Time-Domain Signal',
                                save_name: Optional[str] = None):
        """
        Plot time-domain representation of a signal.
        
        Args:
            signal: Signal array (2, length) for I/Q or (length,) for real
            title: Plot title
            save_name: Filename to save plot
        """
        fig, axes = plt.subplots(2, 1, figsize=(12, 6))
        
        if signal.ndim == 2:
            # I/Q signal
            axes[0].plot(signal[0], 'b-', linewidth=0.5, label='I (In-phase)')
            axes[0].set_ylabel('Amplitude')
            axes[0].set_title('In-phase Component')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            axes[1].plot(signal[1], 'r-', linewidth=0.5, label='Q (Quadrature)')
            axes[1].set_xlabel('Sample Index')
            axes[1].set_ylabel('Amplitude')
            axes[1].set_title('Quadrature Component')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        else:
            axes[0].plot(signal, 'b-', linewidth=0.5)
            axes[0].set_xlabel('Sample Index')
            axes[0].set_ylabel('Amplitude')
            axes[1].axis('off')
        
        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_fft_spectrum(self, frequencies: np.ndarray, magnitude: np.ndarray,
                          title: str = 'FFT Spectrum',
                          save_name: Optional[str] = None):
        """
        Plot FFT magnitude spectrum.
        
        Args:
            frequencies: Frequency bins
            magnitude: FFT magnitude
            title: Plot title
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(12, 5))
        
        ax.plot(frequencies, magnitude, 'b-', linewidth=0.8)
        ax.fill_between(frequencies, magnitude, alpha=0.3)
        ax.set_xlabel('Frequency', fontsize=12)
        ax.set_ylabel('Magnitude', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_spectrogram(self, spectrogram: np.ndarray,
                         title: str = 'Spectrogram',
                         save_name: Optional[str] = None):
        """
        Plot spectrogram image.
        
        Args:
            spectrogram: 2D spectrogram array
            title: Plot title
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        im = ax.imshow(spectrogram, aspect='auto', origin='lower', cmap='viridis')
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Power (dB)', fontsize=10)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=150, bbox_inches='tight')
        plt.close()

    
    def plot_class_spectrograms(self, spectrograms: Dict[str, np.ndarray],
                                save_name: Optional[str] = None):
        """
        Plot sample spectrograms for each class.
        
        Args:
            spectrograms: Dictionary mapping class names to spectrogram arrays
            save_name: Filename to save plot
        """
        n_classes = len(spectrograms)
        fig, axes = plt.subplots(1, n_classes, figsize=(4*n_classes, 4))
        
        if n_classes == 1:
            axes = [axes]
        
        for ax, (class_name, spec) in zip(axes, spectrograms.items()):
            if spec.ndim == 3:
                spec = spec[:, :, 0]
            im = ax.imshow(spec, aspect='auto', origin='lower', cmap='viridis')
            ax.set_title(class_name, fontsize=12, fontweight='bold')
            ax.set_xlabel('Time')
            ax.set_ylabel('Frequency')
        
        fig.suptitle('Sample Spectrograms by Signal Class', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_training_history(self, history: Dict,
                              save_name: Optional[str] = None):
        """
        Plot training accuracy and loss curves.
        
        Args:
            history: Training history dictionary
            save_name: Filename to save plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Accuracy plot
        axes[0].plot(history['accuracy'], 'b-', label='Training', linewidth=2)
        axes[0].plot(history['val_accuracy'], 'r-', label='Validation', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # Loss plot
        axes[1].plot(history['loss'], 'b-', label='Training', linewidth=2)
        axes[1].plot(history['val_loss'], 'r-', label='Validation', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Loss', fontsize=12)
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_confusion_matrix(self, cm: np.ndarray, class_names: List[str],
                              normalize: bool = True,
                              save_name: Optional[str] = None):
        """
        Plot confusion matrix heatmap.
        
        Args:
            cm: Confusion matrix array
            class_names: List of class names
            normalize: Whether to normalize the matrix
            save_name: Filename to save plot
        """
        if normalize:
            cm_normalized = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-8)
            cm_display = cm_normalized
            fmt = '.2f'
            title = 'Normalized Confusion Matrix'
        else:
            cm_display = cm
            fmt = 'd'
            title = 'Confusion Matrix'
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        sns.heatmap(cm_display, annot=True, fmt=fmt, cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names,
                    ax=ax, cbar_kws={'label': 'Proportion' if normalize else 'Count'})
        
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_roc_curves(self, roc_data: Dict, save_name: Optional[str] = None):
        """
        Plot ROC curves for all classes.
        
        Args:
            roc_data: Dictionary with ROC curve data per class
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(roc_data)))
        
        for (class_name, data), color in zip(roc_data.items(), colors):
            ax.plot(data['fpr'], data['tpr'], color=color, linewidth=2,
                    label=f"{class_name} (AUC = {data['auc']:.3f})")
        
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves - Multi-class Classification', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=150, bbox_inches='tight')
        plt.close()

    
    def plot_per_class_metrics(self, metrics: Dict, class_names: List[str],
                               save_name: Optional[str] = None):
        """
        Plot per-class precision, recall, and F1-score.
        
        Args:
            metrics: Dictionary with per-class metrics
            class_names: List of class names
            save_name: Filename to save plot
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(class_names))
        width = 0.25
        
        precision = [metrics[c]['precision'] for c in class_names]
        recall = [metrics[c]['recall'] for c in class_names]
        f1 = [metrics[c]['f1'] for c in class_names]
        
        bars1 = ax.bar(x - width, precision, width, label='Precision', color='steelblue')
        bars2 = ax.bar(x, recall, width, label='Recall', color='darkorange')
        bars3 = ax.bar(x + width, f1, width, label='F1-Score', color='forestgreen')
        
        ax.set_xlabel('Signal Class', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Per-Class Classification Metrics', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, fontsize=11)
        ax.legend(fontsize=10)
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.2f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3), textcoords="offset points",
                           ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=150, bbox_inches='tight')
        plt.close()
    
    def plot_signal_comparison(self, signals: Dict[str, np.ndarray],
                               save_name: Optional[str] = None):
        """
        Plot comparison of different signal types.
        
        Args:
            signals: Dictionary mapping class names to signal arrays
            save_name: Filename to save plot
        """
        n_classes = len(signals)
        fig, axes = plt.subplots(n_classes, 2, figsize=(14, 3*n_classes))
        
        for i, (class_name, signal) in enumerate(signals.items()):
            # Time domain
            if signal.ndim == 2:
                axes[i, 0].plot(signal[0], 'b-', linewidth=0.5, alpha=0.8)
                axes[i, 0].plot(signal[1], 'r-', linewidth=0.5, alpha=0.8)
            else:
                axes[i, 0].plot(signal, 'b-', linewidth=0.5)
            axes[i, 0].set_title(f'{class_name} - Time Domain', fontsize=11)
            axes[i, 0].set_ylabel('Amplitude')
            axes[i, 0].grid(True, alpha=0.3)
            
            # Frequency domain
            if signal.ndim == 2:
                complex_signal = signal[0] + 1j * signal[1]
            else:
                complex_signal = signal
            fft_mag = np.abs(np.fft.fftshift(np.fft.fft(complex_signal)))
            axes[i, 1].plot(fft_mag, 'g-', linewidth=0.8)
            axes[i, 1].set_title(f'{class_name} - Frequency Domain', fontsize=11)
            axes[i, 1].set_ylabel('Magnitude')
            axes[i, 1].grid(True, alpha=0.3)
        
        axes[-1, 0].set_xlabel('Sample Index')
        axes[-1, 1].set_xlabel('Frequency Bin')
        
        fig.suptitle('Signal Type Comparison', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_name:
            plt.savefig(os.path.join(self.output_dir, save_name), dpi=150, bbox_inches='tight')
        plt.close()
    
    def create_summary_dashboard(self, training_history: Dict,
                                 evaluation_results: Dict,
                                 class_names: List[str],
                                 save_name: str = 'summary_dashboard.png'):
        """
        Create comprehensive summary dashboard.
        
        Args:
            training_history: Training history dictionary
            evaluation_results: Evaluation results dictionary
            class_names: List of class names
            save_name: Filename to save plot
        """
        fig = plt.figure(figsize=(16, 12))
        
        # Training accuracy
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(training_history['accuracy'], 'b-', label='Train', linewidth=2)
        ax1.plot(training_history['val_accuracy'], 'r-', label='Val', linewidth=2)
        ax1.set_title('Training Accuracy', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Training loss
        ax2 = fig.add_subplot(2, 2, 2)
        ax2.plot(training_history['loss'], 'b-', label='Train', linewidth=2)
        ax2.plot(training_history['val_loss'], 'r-', label='Val', linewidth=2)
        ax2.set_title('Training Loss', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Confusion matrix
        ax3 = fig.add_subplot(2, 2, 3)
        cm = evaluation_results['confusion_matrix']
        cm_normalized = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-8)
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names, ax=ax3)
        ax3.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Predicted')
        ax3.set_ylabel('True')
        
        # Metrics summary
        ax4 = fig.add_subplot(2, 2, 4)
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        values = [
            evaluation_results['accuracy'],
            evaluation_results['precision_macro'],
            evaluation_results['recall_macro'],
            evaluation_results['f1_macro']
        ]
        colors = ['steelblue', 'darkorange', 'forestgreen', 'crimson']
        bars = ax4.bar(metrics, values, color=colors)
        ax4.set_title('Overall Metrics', fontsize=12, fontweight='bold')
        ax4.set_ylim(0, 1.1)
        ax4.grid(True, alpha=0.3, axis='y')
        
        for bar, val in zip(bars, values):
            ax4.annotate(f'{val:.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, val),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        fig.suptitle('ML-Based Spectrum Classification - Performance Summary',
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        plt.savefig(os.path.join(self.output_dir, save_name), dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Summary dashboard saved to {os.path.join(self.output_dir, save_name)}")
