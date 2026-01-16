"""
Data Loading and Exploratory Analysis Module
Handles loading RF signal datasets and performing initial exploration.
"""

import numpy as np
import pandas as pd
import os
import json
import glob
from typing import Tuple, Dict, List, Optional


class SpectrumDataLoader:
    """Loads and manages RF signal datasets for spectrum classification."""
    
    def __init__(self, data_path: str = "data"):
        self.data_path = data_path
        self.signals = None
        self.labels = None
        self.metadata_list = []
        self.class_names = None
        self.metadata = {}
    
    def load_kaggle_rf_dataset(self, segment_length: int = 1024, 
                                max_segments_per_file: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load the Kaggle RF signal dataset with Wi-Fi, LTE, and 5G-NR signals.
        
        Args:
            segment_length: Length of each signal segment (samples)
            max_segments_per_file: Maximum segments to extract per file
        
        Returns:
            signals: Array of shape (N, 2, segment_length) with I/Q data
            labels: Array of string labels
        """
        signals_list = []
        labels_list = []
        
        # Define class mappings
        class_folders = {
            'Wi-Fi': os.path.join(self.data_path, 'Wi-Fi'),
            'LTE': os.path.join(self.data_path, 'LTE'),
            '5G-NR': os.path.join(self.data_path, '5G-NR')
        }
        
        for class_name, class_path in class_folders.items():
            if not os.path.exists(class_path):
                print(f"Warning: {class_path} not found, skipping {class_name}")
                continue
            
            # Find all .data files recursively
            data_files = glob.glob(os.path.join(class_path, '**', '*.data'), recursive=True)
            print(f"Found {len(data_files)} files for {class_name}")
            
            for data_file in data_files:
                try:
                    # Load I/Q data
                    segments, file_metadata = self._load_iq_file(
                        data_file, segment_length, max_segments_per_file
                    )
                    
                    if segments is not None and len(segments) > 0:
                        signals_list.extend(segments)
                        labels_list.extend([class_name] * len(segments))
                        self.metadata_list.append({
                            'file': data_file,
                            'class': class_name,
                            'segments': len(segments),
                            **file_metadata
                        })
                except Exception as e:
                    print(f"Error loading {data_file}: {e}")
        
        if not signals_list:
            print("No data loaded. Generating synthetic dataset...")
            return self.generate_synthetic_dataset()
        
        self.signals = np.array(signals_list)
        self.labels = np.array(labels_list)
        self.class_names = list(class_folders.keys())
        
        self._compute_metadata()
        print(f"\nLoaded {len(self.signals)} signal segments from real dataset")
        return self.signals, self.labels

    
    def _load_iq_file(self, filepath: str, segment_length: int,
                      max_segments: int) -> Tuple[List[np.ndarray], Dict]:
        """
        Load a single .data file containing I/Q samples.
        
        Args:
            filepath: Path to .data file
            segment_length: Length of each segment
            max_segments: Maximum segments to extract
        
        Returns:
            segments: List of signal segments
            metadata: File metadata from JSON
        """
        # Load raw int16 data
        raw_data = np.fromfile(filepath, dtype=np.int16)
        
        # Convert to complex I/Q
        i_samples = raw_data[0::2].astype(np.float32)
        q_samples = raw_data[1::2].astype(np.float32)
        
        # Normalize to [-1, 1] range
        max_val = max(np.abs(i_samples).max(), np.abs(q_samples).max(), 1)
        i_samples = i_samples / max_val
        q_samples = q_samples / max_val
        
        # Load metadata if JSON exists
        json_path = filepath.replace('.data', '.json')
        metadata = {}
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                metadata = json.load(f)
        
        # Segment the signal
        total_samples = len(i_samples)
        n_segments = min(total_samples // segment_length, max_segments)
        
        segments = []
        for i in range(n_segments):
            start = i * segment_length
            end = start + segment_length
            
            segment = np.stack([
                i_samples[start:end],
                q_samples[start:end]
            ])
            segments.append(segment)
        
        return segments, metadata
    
    def generate_synthetic_dataset(self, n_samples_per_class: int = 500, 
                                   signal_length: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic RF signals for demonstration.
        Creates WiFi, LTE, and 5G-NR signal patterns.
        """
        np.random.seed(42)
        
        self.class_names = ['Wi-Fi', 'LTE', '5G-NR']
        
        signals_list = []
        labels_list = []
        
        t = np.linspace(0, 1, signal_length)
        
        for _ in range(n_samples_per_class):
            # Wi-Fi: OFDM with 802.11ax characteristics
            wifi_freq = np.random.uniform(2.4e3, 2.5e3)
            wifi_signal = np.zeros(signal_length, dtype=complex)
            for k in range(64):  # 64 subcarriers
                subcarrier_freq = wifi_freq + k * 0.3125
                phase = np.random.uniform(0, 2*np.pi)
                wifi_signal += np.exp(1j * (2*np.pi*subcarrier_freq*t/1e4 + phase))
            wifi_signal += 0.1 * (np.random.randn(signal_length) + 1j*np.random.randn(signal_length))
            signals_list.append(np.stack([wifi_signal.real, wifi_signal.imag]))
            labels_list.append('Wi-Fi')
            
            # LTE: SC-FDMA with resource blocks
            lte_freq = np.random.uniform(700, 2600)
            lte_signal = np.zeros(signal_length, dtype=complex)
            for rb in range(12):  # 12 subcarriers per RB
                rb_freq = lte_freq + rb * 180
                lte_signal += np.exp(1j * 2*np.pi*rb_freq*t/1e4) * np.sin(2*np.pi*15*t)
            lte_signal += 0.15 * (np.random.randn(signal_length) + 1j*np.random.randn(signal_length))
            signals_list.append(np.stack([lte_signal.real, lte_signal.imag]))
            labels_list.append('LTE')
            
            # 5G-NR: OFDM with wider bandwidth and more subcarriers
            nr_freq = np.random.uniform(3.5e3, 6e3)
            nr_signal = np.zeros(signal_length, dtype=complex)
            for k in range(128):  # More subcarriers for 5G
                subcarrier_freq = nr_freq + k * 0.12
                phase = np.random.uniform(0, 2*np.pi)
                nr_signal += np.exp(1j * (2*np.pi*subcarrier_freq*t/1e4 + phase))
            nr_signal += 0.08 * (np.random.randn(signal_length) + 1j*np.random.randn(signal_length))
            signals_list.append(np.stack([nr_signal.real, nr_signal.imag]))
            labels_list.append('5G-NR')
        
        self.signals = np.array(signals_list)
        self.labels = np.array(labels_list)
        
        self._compute_metadata()
        print(f"Generated synthetic dataset: {self.signals.shape[0]} samples")
        return self.signals, self.labels

    
    def _compute_metadata(self):
        """Compute dataset metadata and statistics."""
        if self.signals is not None:
            self.metadata = {
                'n_samples': len(self.signals),
                'signal_shape': self.signals.shape[1:],
                'n_classes': len(set(self.labels)),
                'class_distribution': pd.Series(self.labels).value_counts().to_dict(),
                'signal_stats': {
                    'mean': float(np.mean(self.signals)),
                    'std': float(np.std(self.signals)),
                    'min': float(np.min(self.signals)),
                    'max': float(np.max(self.signals))
                }
            }
    
    def get_exploratory_analysis(self) -> Dict:
        """Return exploratory analysis results."""
        if self.signals is None:
            raise ValueError("No data loaded. Call load_* method first.")
        
        analysis = {
            'dataset_info': self.metadata,
            'class_names': self.class_names,
            'sample_signals': {
                cls: self.signals[self.labels == cls][:5] 
                for cls in self.class_names
            },
            'file_metadata': self.metadata_list
        }
        return analysis
    
    def get_class_samples(self, class_name: str, n_samples: int = 10) -> np.ndarray:
        """Get sample signals for a specific class."""
        mask = self.labels == class_name
        return self.signals[mask][:n_samples]
    
    def get_dataset_summary(self) -> str:
        """Get a formatted summary of the loaded dataset."""
        if self.signals is None:
            return "No data loaded."
        
        summary = f"""
Dataset Summary:
================
Total Samples: {len(self.signals)}
Signal Shape: {self.signals.shape[1:]}
Classes: {', '.join(self.class_names)}

Class Distribution:
"""
        for cls, count in self.metadata['class_distribution'].items():
            pct = count / len(self.signals) * 100
            summary += f"  {cls}: {count} ({pct:.1f}%)\n"
        
        summary += f"""
Signal Statistics:
  Mean: {self.metadata['signal_stats']['mean']:.6f}
  Std:  {self.metadata['signal_stats']['std']:.6f}
  Min:  {self.metadata['signal_stats']['min']:.6f}
  Max:  {self.metadata['signal_stats']['max']:.6f}
"""
        return summary
