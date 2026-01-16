"""
Feature Extraction Module
Implements FFT, STFT, and spectrogram generation for spectrum analysis.
"""

import numpy as np
from scipy import signal as scipy_signal
from typing import Tuple, Optional


class FeatureExtractor:
    """Extracts frequency-domain features from RF signals."""
    
    def __init__(self, sample_rate: float = 1.0):
        self.sample_rate = sample_rate
    
    def compute_fft(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Fast Fourier Transform of a signal.
        
        Args:
            signal: Time-domain signal (can be 1D or 2D with I/Q channels)
        
        Returns:
            frequencies: Frequency bins
            magnitude: FFT magnitude spectrum
        """
        if signal.ndim == 2:
            # Combine I/Q channels into complex signal
            complex_signal = signal[0] + 1j * signal[1]
        else:
            complex_signal = signal
        
        n = len(complex_signal)
        fft_result = np.fft.fftshift(np.fft.fft(complex_signal))
        frequencies = np.fft.fftshift(np.fft.fftfreq(n, 1/self.sample_rate))
        magnitude = np.abs(fft_result)
        
        return frequencies, magnitude
    
    def compute_stft(self, signal: np.ndarray, 
                     nperseg: int = 256,
                     noverlap: Optional[int] = None,
                     window: str = 'hann') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute Short-Time Fourier Transform.
        
        Args:
            signal: Time-domain signal
            nperseg: Length of each segment
            noverlap: Number of overlapping points
            window: Window function
        
        Returns:
            frequencies: Frequency bins
            times: Time bins
            Zxx: STFT magnitude matrix
        """
        if signal.ndim == 2:
            complex_signal = signal[0] + 1j * signal[1]
        else:
            complex_signal = signal
        
        if noverlap is None:
            noverlap = nperseg // 2
        
        frequencies, times, Zxx = scipy_signal.stft(
            complex_signal, 
            fs=self.sample_rate,
            nperseg=nperseg,
            noverlap=noverlap,
            window=window
        )
        
        return frequencies, times, np.abs(Zxx)
    
    def generate_spectrogram(self, signal: np.ndarray,
                            nperseg: int = 64,
                            noverlap: Optional[int] = None,
                            mode: str = 'magnitude') -> np.ndarray:
        """
        Generate spectrogram image from signal.
        
        Args:
            signal: Time-domain signal
            nperseg: Segment length for STFT
            noverlap: Overlap between segments
            mode: 'magnitude', 'power', or 'psd'
        
        Returns:
            spectrogram: 2D spectrogram array
        """
        if signal.ndim == 2:
            complex_signal = signal[0] + 1j * signal[1]
        else:
            complex_signal = signal
        
        if noverlap is None:
            noverlap = nperseg // 2
        
        _, _, Sxx = scipy_signal.spectrogram(
            complex_signal,
            fs=self.sample_rate,
            nperseg=nperseg,
            noverlap=noverlap,
            mode=mode
        )
        
        # Convert to dB scale
        spectrogram = 10 * np.log10(np.abs(Sxx) + 1e-10)
        
        return spectrogram

    
    def generate_spectrogram_batch(self, signals: np.ndarray,
                                   target_shape: Tuple[int, int] = (64, 64),
                                   nperseg: int = 64) -> np.ndarray:
        """
        Generate spectrograms for a batch of signals.
        
        Args:
            signals: Batch of signals (N, channels, length)
            target_shape: Output spectrogram shape (height, width)
            nperseg: Segment length for STFT
        
        Returns:
            spectrograms: Batch of spectrograms (N, height, width, 1)
        """
        n_samples = len(signals)
        spectrograms = np.zeros((n_samples, target_shape[0], target_shape[1], 1))
        
        for i in range(n_samples):
            spec = self.generate_spectrogram(signals[i], nperseg=nperseg)
            
            # Resize to target shape
            spec_resized = self._resize_spectrogram(spec, target_shape)
            
            # Normalize spectrogram
            spec_normalized = (spec_resized - np.min(spec_resized)) / (np.max(spec_resized) - np.min(spec_resized) + 1e-8)
            
            spectrograms[i, :, :, 0] = spec_normalized
        
        return spectrograms
    
    def _resize_spectrogram(self, spectrogram: np.ndarray, 
                           target_shape: Tuple[int, int]) -> np.ndarray:
        """Resize spectrogram to target shape using interpolation."""
        from scipy.ndimage import zoom
        
        zoom_factors = (target_shape[0] / spectrogram.shape[0],
                       target_shape[1] / spectrogram.shape[1])
        
        return zoom(spectrogram, zoom_factors, order=1)
    
    def extract_statistical_features(self, signal: np.ndarray) -> np.ndarray:
        """
        Extract statistical features from signal.
        
        Args:
            signal: Input signal
        
        Returns:
            features: Array of statistical features
        """
        if signal.ndim == 2:
            signal_flat = signal.flatten()
        else:
            signal_flat = signal
        
        features = [
            np.mean(signal_flat),
            np.std(signal_flat),
            np.var(signal_flat),
            np.max(signal_flat),
            np.min(signal_flat),
            np.median(signal_flat),
            np.percentile(signal_flat, 25),
            np.percentile(signal_flat, 75),
            self._compute_kurtosis(signal_flat),
            self._compute_skewness(signal_flat),
            np.sqrt(np.mean(signal_flat**2)),  # RMS
            np.max(np.abs(signal_flat)),  # Peak
        ]
        
        return np.array(features)
    
    def _compute_kurtosis(self, x: np.ndarray) -> float:
        """Compute kurtosis of signal."""
        n = len(x)
        mean = np.mean(x)
        std = np.std(x)
        if std == 0:
            return 0
        return np.sum((x - mean)**4) / (n * std**4) - 3
    
    def _compute_skewness(self, x: np.ndarray) -> float:
        """Compute skewness of signal."""
        n = len(x)
        mean = np.mean(x)
        std = np.std(x)
        if std == 0:
            return 0
        return np.sum((x - mean)**3) / (n * std**3)
    
    def compute_power_spectral_density(self, signal: np.ndarray,
                                       nperseg: int = 256) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Power Spectral Density using Welch's method.
        
        Args:
            signal: Input signal
            nperseg: Segment length
        
        Returns:
            frequencies: Frequency bins
            psd: Power spectral density
        """
        if signal.ndim == 2:
            complex_signal = signal[0] + 1j * signal[1]
        else:
            complex_signal = signal
        
        frequencies, psd = scipy_signal.welch(
            complex_signal,
            fs=self.sample_rate,
            nperseg=nperseg
        )
        
        return frequencies, np.abs(psd)
    
    def extract_spectral_features(self, signal: np.ndarray) -> np.ndarray:
        """
        Extract spectral features from signal.
        
        Args:
            signal: Input signal
        
        Returns:
            features: Array of spectral features
        """
        freqs, magnitude = self.compute_fft(signal)
        
        # Spectral centroid
        centroid = np.sum(freqs * magnitude) / (np.sum(magnitude) + 1e-8)
        
        # Spectral bandwidth
        bandwidth = np.sqrt(np.sum(((freqs - centroid)**2) * magnitude) / (np.sum(magnitude) + 1e-8))
        
        # Spectral rolloff (95%)
        cumsum = np.cumsum(magnitude)
        rolloff_idx = np.searchsorted(cumsum, 0.95 * cumsum[-1])
        rolloff = freqs[min(rolloff_idx, len(freqs)-1)]
        
        # Spectral flatness
        geometric_mean = np.exp(np.mean(np.log(magnitude + 1e-10)))
        arithmetic_mean = np.mean(magnitude)
        flatness = geometric_mean / (arithmetic_mean + 1e-8)
        
        # Peak frequency
        peak_freq = freqs[np.argmax(magnitude)]
        
        return np.array([centroid, bandwidth, rolloff, flatness, peak_freq])
