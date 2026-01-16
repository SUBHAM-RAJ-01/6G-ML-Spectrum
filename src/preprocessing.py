"""
Signal Preprocessing Module
Handles normalization, noise handling, and signal conditioning.
"""

import numpy as np
from typing import Tuple, Optional
from scipy import signal as scipy_signal


class SignalPreprocessor:
    """Preprocesses RF signals for machine learning."""
    
    def __init__(self):
        self.normalization_params = {}
    
    def normalize(self, signals: np.ndarray, method: str = 'standard') -> np.ndarray:
        """
        Normalize signals using specified method.
        
        Args:
            signals: Input signals array
            method: 'standard' (z-score), 'minmax', or 'power'
        
        Returns:
            Normalized signals
        """
        if method == 'standard':
            mean = np.mean(signals)
            std = np.std(signals)
            self.normalization_params = {'mean': mean, 'std': std, 'method': method}
            return (signals - mean) / (std + 1e-8)
        
        elif method == 'minmax':
            min_val = np.min(signals)
            max_val = np.max(signals)
            self.normalization_params = {'min': min_val, 'max': max_val, 'method': method}
            return (signals - min_val) / (max_val - min_val + 1e-8)
        
        elif method == 'power':
            # Normalize by signal power
            power = np.sqrt(np.mean(signals**2, axis=-1, keepdims=True))
            self.normalization_params = {'method': method}
            return signals / (power + 1e-8)
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    def denoise(self, signals: np.ndarray, method: str = 'wavelet', 
                threshold: float = 0.1) -> np.ndarray:
        """
        Apply denoising to signals.
        
        Args:
            signals: Input signals
            method: 'wavelet', 'lowpass', or 'median'
            threshold: Denoising threshold
        
        Returns:
            Denoised signals
        """
        denoised = np.zeros_like(signals)
        
        for i in range(len(signals)):
            if method == 'lowpass':
                # Low-pass Butterworth filter
                b, a = scipy_signal.butter(4, 0.8, btype='low')
                for ch in range(signals.shape[1]):
                    denoised[i, ch] = scipy_signal.filtfilt(b, a, signals[i, ch])
            
            elif method == 'median':
                # Median filter
                for ch in range(signals.shape[1]):
                    denoised[i, ch] = scipy_signal.medfilt(signals[i, ch], kernel_size=5)
            
            elif method == 'wavelet':
                # Simple wavelet-like denoising using FFT
                for ch in range(signals.shape[1]):
                    fft = np.fft.fft(signals[i, ch])
                    magnitude = np.abs(fft)
                    threshold_val = threshold * np.max(magnitude)
                    fft[magnitude < threshold_val] = 0
                    denoised[i, ch] = np.real(np.fft.ifft(fft))
            else:
                denoised[i] = signals[i]
        
        return denoised

    
    def apply_window(self, signals: np.ndarray, window_type: str = 'hann') -> np.ndarray:
        """
        Apply windowing function to signals.
        
        Args:
            signals: Input signals
            window_type: 'hann', 'hamming', 'blackman', or 'kaiser'
        
        Returns:
            Windowed signals
        """
        signal_length = signals.shape[-1]
        
        if window_type == 'hann':
            window = np.hanning(signal_length)
        elif window_type == 'hamming':
            window = np.hamming(signal_length)
        elif window_type == 'blackman':
            window = np.blackman(signal_length)
        elif window_type == 'kaiser':
            window = np.kaiser(signal_length, beta=14)
        else:
            window = np.ones(signal_length)
        
        return signals * window
    
    def remove_dc_offset(self, signals: np.ndarray) -> np.ndarray:
        """Remove DC offset from signals."""
        return signals - np.mean(signals, axis=-1, keepdims=True)
    
    def resample(self, signals: np.ndarray, target_length: int) -> np.ndarray:
        """Resample signals to target length."""
        resampled = np.zeros((signals.shape[0], signals.shape[1], target_length))
        
        for i in range(len(signals)):
            for ch in range(signals.shape[1]):
                resampled[i, ch] = scipy_signal.resample(signals[i, ch], target_length)
        
        return resampled
    
    def augment_signal(self, signal: np.ndarray, augmentation: str = 'noise') -> np.ndarray:
        """
        Apply data augmentation to a signal.
        
        Args:
            signal: Single signal sample
            augmentation: 'noise', 'shift', 'scale', or 'flip'
        
        Returns:
            Augmented signal
        """
        if augmentation == 'noise':
            noise_level = np.random.uniform(0.01, 0.1)
            return signal + noise_level * np.random.randn(*signal.shape)
        
        elif augmentation == 'shift':
            shift = np.random.randint(-50, 50)
            return np.roll(signal, shift, axis=-1)
        
        elif augmentation == 'scale':
            scale = np.random.uniform(0.8, 1.2)
            return signal * scale
        
        elif augmentation == 'flip':
            return np.flip(signal, axis=-1)
        
        return signal
    
    def preprocess_pipeline(self, signals: np.ndarray, 
                           normalize: bool = True,
                           denoise: bool = True,
                           remove_dc: bool = True,
                           window: bool = False) -> np.ndarray:
        """
        Apply full preprocessing pipeline.
        
        Args:
            signals: Input signals
            normalize: Apply normalization
            denoise: Apply denoising
            remove_dc: Remove DC offset
            window: Apply windowing
        
        Returns:
            Preprocessed signals
        """
        processed = signals.copy()
        
        if remove_dc:
            processed = self.remove_dc_offset(processed)
        
        if denoise:
            processed = self.denoise(processed, method='lowpass')
        
        if window:
            processed = self.apply_window(processed)
        
        if normalize:
            processed = self.normalize(processed, method='standard')
        
        return processed
