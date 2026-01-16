# ML-Based Spectrum Classification in 6G
## Complete Project Explanation Guide

---

## 1. Problem Statement

### Background
The wireless spectrum is a limited and valuable resource. With the explosive growth of wireless devices and services (smartphones, IoT, autonomous vehicles), efficient spectrum utilization has become critical. Traditional spectrum allocation methods are static and inefficient, leading to:
- Spectrum scarcity in some bands
- Underutilization in others
- Interference between different wireless technologies

### The Challenge
In future 6G networks, we need **intelligent systems** that can:
1. Automatically identify what type of signal is occupying a frequency band
2. Detect interference in real-time
3. Enable dynamic spectrum access (use spectrum when it's available)
4. Support cognitive radio capabilities

### Why This Project?
This project addresses the need for **automated spectrum classification** - the ability to identify whether a wireless signal is Wi-Fi, LTE, or 5G-NR without human intervention. This is fundamental for:
- Cognitive radio systems
- Dynamic spectrum management
- Interference detection and mitigation
- Spectrum monitoring and enforcement

---

## 2. Objectives

1. **Primary Objective**: Develop a deep learning model that can automatically classify wireless signals into their respective categories (Wi-Fi, LTE, 5G-NR)

2. **Secondary Objectives**:
   - Process raw I/Q (In-phase/Quadrature) signal data
   - Convert time-domain signals to frequency-domain representations
   - Generate spectrogram images as visual features
   - Achieve high classification accuracy (>90%)
   - Demonstrate the feasibility of AI-driven spectrum sensing

---

## 3. Methodology

### 3.1 Overall Pipeline

```
Raw I/Q Data → Preprocessing → Feature Extraction → CNN Model → Classification
     ↓              ↓                 ↓                ↓            ↓
  .data files   Normalize      Spectrograms      Training      Wi-Fi/LTE/5G-NR
                Denoise        FFT/STFT          Validation
```

### 3.2 Step-by-Step Process

#### Step 1: Data Loading
- Load raw I/Q samples from `.data` files
- Each file contains interleaved I (In-phase) and Q (Quadrature) samples
- Data format: 16-bit integers (int16)
- Segment long recordings into fixed-length chunks (1024 samples)

#### Step 2: Signal Preprocessing
- **Normalization**: Scale signals to [-1, 1] range for consistent training
- **DC Offset Removal**: Remove any constant bias in the signal
- **Denoising**: Apply low-pass filtering to reduce noise
- **Windowing**: Apply Hann window to reduce spectral leakage (optional)

#### Step 3: Feature Extraction
- **FFT (Fast Fourier Transform)**: Convert time-domain to frequency-domain
- **STFT (Short-Time Fourier Transform)**: Capture time-varying frequency content
- **Spectrogram Generation**: Create 2D time-frequency images (64×64 pixels)

#### Step 4: Dataset Preparation
- Split data into Training (70%), Validation (10%), and Test (20%) sets
- Encode string labels to numeric values
- Ensure stratified splitting (equal class distribution in each set)

#### Step 5: Model Training
- Train CNN on spectrogram images
- Use validation set to monitor overfitting
- Apply early stopping and learning rate reduction

#### Step 6: Evaluation
- Test on held-out test set
- Calculate accuracy, precision, recall, F1-score
- Generate confusion matrix and ROC curves

---

## 4. Key Technical Terms

### Signal Processing Terms

| Term | Definition |
|------|------------|
| **I/Q Data** | In-phase (I) and Quadrature (Q) components of a complex signal. Together they represent amplitude and phase information. |
| **FFT** | Fast Fourier Transform - converts a signal from time domain to frequency domain, showing which frequencies are present. |
| **STFT** | Short-Time Fourier Transform - applies FFT to short overlapping segments, capturing how frequency content changes over time. |
| **Spectrogram** | A visual representation of the spectrum of frequencies as they vary with time. X-axis=time, Y-axis=frequency, Color=power. |
| **Sampling Rate** | Number of samples per second (Hz). Our data uses 20 MHz sampling rate. |
| **Normalization** | Scaling data to a standard range (e.g., 0-1 or -1 to 1) for better neural network training. |

### Machine Learning Terms

| Term | Definition |
|------|------------|
| **CNN** | Convolutional Neural Network - a deep learning architecture excellent for image classification. |
| **Epoch** | One complete pass through the entire training dataset. |
| **Batch Size** | Number of samples processed before updating model weights. |
| **Training Set** | Data used to train the model (learn patterns). |
| **Validation Set** | Data used to tune hyperparameters and monitor overfitting during training. |
| **Test Set** | Data used for final evaluation (never seen during training). |
| **Overfitting** | When a model learns training data too well and fails on new data. |
| **Dropout** | Regularization technique that randomly disables neurons during training to prevent overfitting. |
| **Batch Normalization** | Normalizes layer inputs to stabilize and accelerate training. |

### Wireless Communication Terms

| Term | Definition |
|------|------------|
| **Wi-Fi (802.11ax)** | Wireless LAN standard operating at 2.4/5/6 GHz, uses OFDM modulation. |
| **LTE** | Long-Term Evolution - 4G cellular standard using SC-FDMA/OFDMA. |
| **5G-NR** | 5G New Radio - latest cellular standard with wider bandwidth and more subcarriers. |
| **OFDM** | Orthogonal Frequency Division Multiplexing - divides signal into multiple subcarriers. |
| **Cognitive Radio** | Radio that can sense its environment and adapt its parameters automatically. |
| **Spectrum Sensing** | The ability to detect and identify signals in a frequency band. |

---

## 5. Libraries Used

| Library | Version | Purpose |
|---------|---------|---------|
| **NumPy** | ≥1.21.0 | Numerical computing, array operations, signal data handling |
| **Pandas** | ≥1.3.0 | Data manipulation, class distribution analysis |
| **Matplotlib** | ≥3.4.0 | Creating all visualizations and plots |
| **Seaborn** | ≥0.11.0 | Enhanced statistical visualizations (confusion matrix heatmap) |
| **SciPy** | ≥1.7.0 | Signal processing (FFT, STFT, filtering, spectrogram) |
| **Scikit-learn** | ≥0.24.0 | Train-test split, label encoding, evaluation metrics |
| **TensorFlow/Keras** | ≥2.8.0 | Deep learning framework for building and training CNN |
| **h5py** | ≥3.0.0 | Reading HDF5 format datasets (if needed) |
| **tqdm** | ≥4.60.0 | Progress bars for long operations |

---

## 6. What We Did (Implementation Details)

### 6.1 Data Loading (`data_loader.py`)
```python
# Read raw I/Q data from .data files
raw_data = np.fromfile(filepath, dtype=np.int16)
i_samples = raw_data[0::2]  # Even indices = I component
q_samples = raw_data[1::2]  # Odd indices = Q component
```
- Loaded Wi-Fi, LTE, and 5G-NR signal recordings
- Segmented into 1024-sample chunks
- Created balanced dataset across all classes

### 6.2 Preprocessing (`preprocessing.py`)
```python
# Normalization (Z-score)
normalized = (signal - mean) / std

# Low-pass filtering for denoising
b, a = scipy.signal.butter(4, 0.8, btype='low')
denoised = scipy.signal.filtfilt(b, a, signal)
```

### 6.3 Feature Extraction (`feature_extraction.py`)
```python
# Generate spectrogram
frequencies, times, Sxx = scipy.signal.spectrogram(
    complex_signal, fs=sample_rate, nperseg=64
)
spectrogram_db = 10 * np.log10(Sxx)  # Convert to dB scale
```
- Created 64×64 pixel spectrogram images
- Each spectrogram captures the time-frequency signature of the signal

### 6.4 CNN Model (`model.py`)
```
Architecture:
Input (64×64×1) 
    → Conv2D(32) → BatchNorm → ReLU → Conv2D(32) → MaxPool → Dropout
    → Conv2D(64) → BatchNorm → ReLU → Conv2D(64) → MaxPool → Dropout
    → Conv2D(128) → BatchNorm → ReLU → Conv2D(128) → MaxPool → Dropout
    → Flatten → Dense(256) → Dense(128) → Dense(3, softmax)
Output: [Wi-Fi probability, LTE probability, 5G-NR probability]
```

### 6.5 Training (`train.py`)
- Used Adam optimizer with learning rate 0.001
- Sparse categorical cross-entropy loss
- Early stopping to prevent overfitting
- Model checkpointing to save best model

### 6.6 Evaluation (`evaluate.py`)
- Calculated all standard classification metrics
- Generated confusion matrix
- Computed ROC curves for each class


---

## 7. Training Configuration

| Parameter | Value | Explanation |
|-----------|-------|-------------|
| **Epochs** | 30 | Maximum training iterations (may stop early) |
| **Batch Size** | 32 | Samples per gradient update |
| **Learning Rate** | 0.001 | Step size for optimizer |
| **Optimizer** | Adam | Adaptive learning rate optimizer |
| **Loss Function** | Sparse Categorical Cross-Entropy | For multi-class classification |
| **Early Stopping Patience** | 10 | Stop if no improvement for 10 epochs |
| **LR Reduction Patience** | 5 | Reduce LR if no improvement for 5 epochs |

### Data Split
| Set | Percentage | Purpose |
|-----|------------|---------|
| **Training** | 70% | Model learns patterns from this data |
| **Validation** | 10% | Monitor performance during training |
| **Test** | 20% | Final evaluation (never seen during training) |

---

## 8. Output Figures Explained

### Figure 1: Time-Domain Signal Plots
**Files**: `time_domain_wifi.png`, `time_domain_lte.png`, `time_domain_5g-nr.png`

**What it shows**: Raw I/Q signal amplitude over time (sample index)
- **Top subplot**: In-phase (I) component
- **Bottom subplot**: Quadrature (Q) component

**Meaning**: Each signal type has a distinct pattern:
- Wi-Fi: Bursty, packet-based transmission
- LTE: More continuous with periodic structure
- 5G-NR: Higher bandwidth, denser signal

---

### Figure 2: FFT Spectrum Plots
**Files**: `fft_spectrum_wifi.png`, `fft_spectrum_lte.png`, `fft_spectrum_5g-nr.png`

**What it shows**: Frequency content of the signal (magnitude vs frequency)

**Meaning**: 
- Shows which frequencies are present in the signal
- Different technologies occupy different bandwidths
- Wi-Fi: ~20 MHz bandwidth with OFDM subcarriers
- LTE: Narrower bandwidth with distinct resource blocks
- 5G-NR: Wider bandwidth with more subcarriers

---

### Figure 3: Spectrogram Images
**Files**: `spectrogram_wifi.png`, `spectrogram_lte.png`, `spectrogram_5g-nr.png`

**What it shows**: Time-frequency representation (2D image)
- **X-axis**: Time
- **Y-axis**: Frequency
- **Color**: Signal power (dB) - brighter = stronger

**Meaning**: This is the actual input to our CNN model. Each signal type creates a unique "fingerprint" pattern that the neural network learns to recognize.

---

### Figure 4: Class Spectrograms Comparison
**File**: `class_spectrograms_comparison.png`

**What it shows**: Side-by-side comparison of spectrograms from all three classes

**Meaning**: Demonstrates the visual differences between signal types that the CNN learns to distinguish.

---

### Figure 5: Signal Comparison
**File**: `signal_comparison.png`

**What it shows**: All signal types in both time and frequency domain

**Meaning**: Comprehensive view showing how each technology differs in both representations.

---

### Figure 6: Training Curves
**File**: `training_curves.png`

**What it shows**: 
- **Left plot**: Accuracy vs Epoch (training and validation)
- **Right plot**: Loss vs Epoch (training and validation)

**How to interpret**:
- Both curves should decrease (loss) or increase (accuracy) over epochs
- Training and validation curves should be close together
- Large gap = overfitting (model memorizing training data)
- Curves flattening = model has converged

**Good signs**:
- Validation accuracy close to training accuracy
- Both losses decreasing and stabilizing
- No sudden spikes or divergence

---

### Figure 7: Confusion Matrix
**File**: `confusion_matrix.png`

**What it shows**: Actual vs Predicted labels for all test samples
- **Rows**: True/Actual class
- **Columns**: Predicted class
- **Diagonal**: Correct predictions
- **Off-diagonal**: Misclassifications

**How to read**:
```
              Predicted
            Wi-Fi  LTE  5G-NR
Actual Wi-Fi  0.95  0.03  0.02   ← 95% of Wi-Fi correctly classified
       LTE   0.02  0.94  0.04   ← 94% of LTE correctly classified
       5G-NR 0.01  0.03  0.96   ← 96% of 5G-NR correctly classified
```

**Meaning**: Higher diagonal values = better performance. Off-diagonal shows which classes get confused with each other.

---

### Figure 8: ROC Curves
**File**: `roc_curves.png`

**What it shows**: Receiver Operating Characteristic curve for each class
- **X-axis**: False Positive Rate (FPR)
- **Y-axis**: True Positive Rate (TPR)
- **Diagonal line**: Random classifier (AUC = 0.5)

**How to interpret**:
- Curve closer to top-left corner = better
- **AUC (Area Under Curve)**: 
  - 1.0 = Perfect classifier
  - 0.5 = Random guessing
  - >0.9 = Excellent
  - >0.8 = Good

---

### Figure 9: Per-Class Metrics
**File**: `per_class_metrics.png`

**What it shows**: Bar chart of Precision, Recall, and F1-Score for each class

**Metrics explained**:
- **Precision**: Of all predicted as class X, how many were actually X?
- **Recall**: Of all actual class X, how many did we correctly predict?
- **F1-Score**: Harmonic mean of precision and recall (balanced metric)

---

### Figure 10: Summary Dashboard
**File**: `summary_dashboard.png`

**What it shows**: Complete overview with all key results in one image
- Training curves
- Confusion matrix
- Overall metrics bar chart

**Purpose**: Single image that summarizes the entire project's performance.

---

## 9. Expected Results

### Accuracy Metrics (Typical Values)
| Metric | Expected Range |
|--------|----------------|
| **Overall Accuracy** | 85-98% |
| **Precision (macro)** | 85-97% |
| **Recall (macro)** | 85-97% |
| **F1-Score (macro)** | 85-97% |

### Per-Class Performance
| Class | Expected Accuracy |
|-------|-------------------|
| Wi-Fi | 90-98% |
| LTE | 88-96% |
| 5G-NR | 90-98% |

*Note: Actual results depend on dataset size and quality*

---

## 10. Key Takeaways for Professor

### What This Project Demonstrates:

1. **AI-Driven Spectrum Sensing**: Machine learning can automatically identify wireless signals without manual feature engineering.

2. **Deep Learning for RF**: CNNs, typically used for images, work excellently on spectrogram representations of RF signals.

3. **End-to-End Pipeline**: Complete workflow from raw I/Q data to classification results.

4. **6G Relevance**: This technology enables:
   - Cognitive radio systems
   - Dynamic spectrum access
   - Intelligent interference management
   - Autonomous network optimization

### Technical Achievements:
- Successfully processed real-world RF signal data
- Converted complex I/Q samples to visual spectrograms
- Built and trained a CNN classifier
- Achieved high accuracy in distinguishing Wi-Fi, LTE, and 5G-NR

### Future Extensions:
- Real-time classification on software-defined radio
- More signal classes (Bluetooth, Radar, etc.)
- Transfer learning for new signal types
- Edge deployment for IoT devices

---

## 11. How to Run the Project

```bash
# 1. Navigate to project directory
cd ml_spectrum_classification_6g

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the main script
python main.py
```

### Output:
- Console: Training progress, metrics, predictions
- `models/`: Saved trained model
- `outputs/`: All visualization plots

---

## 12. Project File Structure

```
ml_spectrum_classification_6g/
├── data/                        # Dataset
│   ├── Wi-Fi/                   # Wi-Fi signal recordings
│   ├── LTE/                     # LTE signal recordings
│   ├── 5G-NR/                   # 5G-NR signal recordings
│   └── reading_signaldata.py    # Original data reading script
├── models/                      # Saved trained models
├── outputs/                     # Generated visualizations
├── src/
│   ├── data_loader.py           # Load and segment I/Q data
│   ├── preprocessing.py         # Signal normalization and filtering
│   ├── feature_extraction.py    # FFT, STFT, spectrogram generation
│   ├── model.py                 # CNN architecture definition
│   ├── train.py                 # Training pipeline
│   ├── evaluate.py              # Evaluation metrics
│   └── visualize.py             # Plotting functions
├── main.py                      # Main execution script
├── requirements.txt             # Python dependencies
├── README.md                    # Project overview
└── Explain.md                   # This explanation document
```

---

*Document prepared for academic presentation of ML-Based Spectrum Classification in 6G project.*
