# ML-Based Spectrum Classification in 6G

An end-to-end intelligent spectrum sensing system that automatically classifies wireless spectrum signals using deep learning, demonstrating AI-driven cognitive spectrum management for future 6G networks.

## Project Overview

This project implements a CNN-based classifier that identifies different wireless signal types (WiFi, LTE/5G, Bluetooth, Noise) from their spectrogram representations, enabling dynamic spectrum access and intelligent resource allocation.

## Features

- Signal preprocessing with normalization and noise handling
- FFT and STFT-based frequency analysis
- Spectrogram generation for visual feature extraction
- CNN model for spectrum classification
- Comprehensive evaluation metrics and visualizations

## Project Structure

```
ml_spectrum_classification_6g/
├── data/                    # Dataset directory
├── models/                  # Saved trained models
├── outputs/                 # Generated plots and results
├── src/
│   ├── data_loader.py       # Data loading and exploration
│   ├── preprocessing.py     # Signal preprocessing
│   ├── feature_extraction.py # FFT, STFT, spectrogram generation
│   ├── model.py             # CNN model architecture
│   ├── train.py             # Model training
│   ├── evaluate.py          # Model evaluation
│   └── visualize.py         # Visualization utilities
├── main.py                  # Main execution script
├── requirements.txt         # Dependencies
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

This project uses RF signal data from Kaggle. Download a radio signal dataset and place it in the `data/` directory. The system expects labeled signal samples with classes like WiFi, LTE, Bluetooth, and Noise.

Recommended datasets:
- RadioML 2016.10A/2018.01A
- DeepSig RF datasets

## Usage

```bash
python main.py
```

## Results

The system outputs:
- Predicted spectrum class for each signal
- Performance metrics (accuracy, precision, recall, F1-score)
- Confusion matrix
- Training curves
- Signal visualizations (time-domain, FFT, spectrograms)

## Relevance to 6G

This project demonstrates key capabilities for 6G networks:
- Cognitive radio and dynamic spectrum access
- AI-driven spectrum management
- Real-time signal classification
- Interference detection and mitigation
