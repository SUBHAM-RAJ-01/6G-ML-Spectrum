"""
ML-Based Spectrum Classification in 6G
======================================
End-to-end intelligent spectrum sensing system for automatic classification
of wireless spectrum signals using deep learning.

This project demonstrates AI-driven cognitive spectrum management for 6G networks.
"""

import os
import sys
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import SpectrumDataLoader
from preprocessing import SignalPreprocessor
from feature_extraction import FeatureExtractor
from model import SpectrumClassifier
from train import TrainingPipeline
from evaluate import ModelEvaluator
from visualize import SpectrumVisualizer


def main():
    """Main execution pipeline for spectrum classification."""
    
    print("="*70)
    print("ML-BASED SPECTRUM CLASSIFICATION IN 6G")
    print("Intelligent Spectrum Sensing for Cognitive Radio Networks")
    print("="*70)
    
    # Configuration
    config = {
        'data_path': 'data',
        'model_path': 'models',
        'output_path': 'outputs',
        'spectrogram_shape': (64, 64),
        'epochs': 30,
        'batch_size': 32,
        'test_size': 0.2,
        'val_size': 0.1,
        'random_state': 42
    }
    
    # Create directories
    for path in [config['data_path'], config['model_path'], config['output_path']]:
        os.makedirs(path, exist_ok=True)
    
    # =========================================================================
    # STEP 1: DATA LOADING AND EXPLORATORY ANALYSIS
    # =========================================================================
    print("\n" + "-"*70)
    print("STEP 1: Data Loading and Exploratory Analysis")
    print("-"*70)
    
    loader = SpectrumDataLoader(config['data_path'])
    
    # Load the Kaggle RF dataset (Wi-Fi, LTE, 5G-NR)
    signals, labels = loader.load_kaggle_rf_dataset(
        segment_length=1024,
        max_segments_per_file=100
    )
    
    print(loader.get_dataset_summary())
    
    # Exploratory analysis
    analysis = loader.get_exploratory_analysis()
    print(f"\nDataset Information:")
    print(f"  Total samples: {analysis['dataset_info']['n_samples']}")
    print(f"  Signal shape: {analysis['dataset_info']['signal_shape']}")
    print(f"  Number of classes: {analysis['dataset_info']['n_classes']}")
    print(f"  Classes: {analysis['class_names']}")
    print(f"\nClass Distribution:")
    for cls, count in analysis['dataset_info']['class_distribution'].items():
        print(f"  {cls}: {count} samples")

    
    # =========================================================================
    # STEP 2: SIGNAL PREPROCESSING
    # =========================================================================
    print("\n" + "-"*70)
    print("STEP 2: Signal Preprocessing")
    print("-"*70)
    
    preprocessor = SignalPreprocessor()
    
    # Apply preprocessing pipeline
    signals_processed = preprocessor.preprocess_pipeline(
        signals,
        normalize=True,
        denoise=True,
        remove_dc=True,
        window=False
    )
    
    print(f"Preprocessing complete:")
    print(f"  Original signal stats - Mean: {np.mean(signals):.4f}, Std: {np.std(signals):.4f}")
    print(f"  Processed signal stats - Mean: {np.mean(signals_processed):.4f}, Std: {np.std(signals_processed):.4f}")
    
    # =========================================================================
    # STEP 3: FEATURE EXTRACTION (FFT, STFT, SPECTROGRAMS)
    # =========================================================================
    print("\n" + "-"*70)
    print("STEP 3: Feature Extraction - FFT, STFT, and Spectrogram Generation")
    print("-"*70)
    
    feature_extractor = FeatureExtractor(sample_rate=1.0)
    
    # Generate spectrograms for all signals
    print("Generating spectrograms...")
    spectrograms = feature_extractor.generate_spectrogram_batch(
        signals_processed,
        target_shape=config['spectrogram_shape'],
        nperseg=64
    )
    
    print(f"Spectrogram generation complete:")
    print(f"  Spectrogram shape: {spectrograms.shape}")
    print(f"  Value range: [{spectrograms.min():.4f}, {spectrograms.max():.4f}]")
    
    # Compute FFT for sample signals (for visualization)
    class_names = analysis['class_names']
    sample_ffts = {}
    sample_spectrograms = {}
    
    for cls in class_names:
        sample_signal = loader.get_class_samples(cls, n_samples=1)[0]
        freqs, magnitude = feature_extractor.compute_fft(sample_signal)
        sample_ffts[cls] = (freqs, magnitude)
        sample_spectrograms[cls] = feature_extractor.generate_spectrogram(sample_signal)
    
    # =========================================================================
    # STEP 4: DATASET PREPARATION AND SPLITTING
    # =========================================================================
    print("\n" + "-"*70)
    print("STEP 4: Dataset Preparation and Train-Test Splitting")
    print("-"*70)
    
    training_pipeline = TrainingPipeline(random_state=config['random_state'])
    
    # Prepare data splits
    data = training_pipeline.prepare_data(
        spectrograms, labels,
        test_size=config['test_size'],
        val_size=config['val_size']
    )
    
    print(f"Data split complete:")
    print(f"  Training samples: {len(data['X_train'])}")
    print(f"  Validation samples: {len(data['X_val'])}")
    print(f"  Test samples: {len(data['X_test'])}")
    print(f"  Number of classes: {data['n_classes']}")
    print(f"  Class names: {data['class_names']}")

    
    # =========================================================================
    # STEP 5: MODEL BUILDING AND TRAINING
    # =========================================================================
    print("\n" + "-"*70)
    print("STEP 5: CNN Model Building and Training")
    print("-"*70)
    
    # Create model
    input_shape = data['X_train'].shape[1:]  # (64, 64, 1)
    num_classes = data['n_classes']
    
    print(f"\nModel Configuration:")
    print(f"  Input shape: {input_shape}")
    print(f"  Output classes: {num_classes}")
    print(f"  Model type: Standard CNN")
    
    classifier = SpectrumClassifier(
        input_shape=input_shape,
        num_classes=num_classes,
        model_type='standard'
    )
    
    print("\nModel Architecture:")
    classifier.summary()
    
    # Train model
    print(f"\nTraining for {config['epochs']} epochs...")
    model_save_path = os.path.join(config['model_path'], 'spectrum_classifier.keras')
    
    history = training_pipeline.train_model(
        classifier,
        data,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        model_save_path=model_save_path
    )
    
    training_summary = training_pipeline.get_training_summary()
    print(f"\nTraining Summary:")
    print(f"  Epochs trained: {training_summary['epochs_trained']}")
    print(f"  Final training accuracy: {training_summary['final_train_accuracy']:.4f}")
    print(f"  Final validation accuracy: {training_summary['final_val_accuracy']:.4f}")
    print(f"  Best validation accuracy: {training_summary['best_val_accuracy']:.4f}")
    
    # =========================================================================
    # STEP 6: MODEL EVALUATION
    # =========================================================================
    print("\n" + "-"*70)
    print("STEP 6: Model Evaluation")
    print("-"*70)
    
    # Make predictions
    y_pred = classifier.predict(data['X_test'])
    y_proba = classifier.predict_proba(data['X_test'])
    
    # Evaluate
    evaluator = ModelEvaluator(data['class_names'])
    eval_results = evaluator.evaluate(data['y_test'], y_pred, y_proba)
    
    # Print evaluation summary
    evaluator.print_evaluation_summary()
    
    # Confidence analysis
    confidence_metrics = evaluator.compute_confidence_metrics(data['y_test'], y_proba)
    print(f"\nConfidence Analysis:")
    print(f"  Mean confidence: {confidence_metrics['mean_confidence']:.4f}")
    print(f"  Mean confidence (correct): {confidence_metrics['mean_confidence_correct']:.4f}")
    print(f"  Mean confidence (incorrect): {confidence_metrics['mean_confidence_incorrect']:.4f}")
    
    # Misclassification analysis
    misclassified = evaluator.get_misclassified_samples(data['y_test'], y_pred)
    print(f"\nMisclassification Analysis:")
    print(f"  Total misclassified: {misclassified['count']}")
    print(f"  Error rate: {misclassified['error_rate']:.4f}")
    if misclassified['confusion_pairs']:
        print(f"  Top confusion pairs:")
        sorted_pairs = sorted(misclassified['confusion_pairs'].items(), 
                             key=lambda x: x[1], reverse=True)[:5]
        for (true_cls, pred_cls), count in sorted_pairs:
            print(f"    {true_cls} -> {pred_cls}: {count}")

    
    # =========================================================================
    # STEP 7: VISUALIZATION
    # =========================================================================
    print("\n" + "-"*70)
    print("STEP 7: Generating Visualizations")
    print("-"*70)
    
    visualizer = SpectrumVisualizer(config['output_path'])
    
    # 1. Time-domain signal plots
    print("  Generating time-domain signal plots...")
    for cls in class_names:
        sample_signal = loader.get_class_samples(cls, n_samples=1)[0]
        visualizer.plot_time_domain_signal(
            sample_signal,
            title=f'{cls} Signal - Time Domain',
            save_name=f'time_domain_{cls.lower()}.png'
        )
    
    # 2. FFT spectrum plots
    print("  Generating FFT spectrum plots...")
    for cls, (freqs, magnitude) in sample_ffts.items():
        visualizer.plot_fft_spectrum(
            freqs, magnitude,
            title=f'{cls} Signal - FFT Spectrum',
            save_name=f'fft_spectrum_{cls.lower()}.png'
        )
    
    # 3. Spectrogram images
    print("  Generating spectrogram images...")
    for cls, spec in sample_spectrograms.items():
        visualizer.plot_spectrogram(
            spec,
            title=f'{cls} Signal - Spectrogram',
            save_name=f'spectrogram_{cls.lower()}.png'
        )
    
    # 4. Class spectrograms comparison
    print("  Generating class comparison plot...")
    visualizer.plot_class_spectrograms(
        sample_spectrograms,
        save_name='class_spectrograms_comparison.png'
    )
    
    # 5. Signal comparison (time and frequency domain)
    print("  Generating signal comparison plot...")
    sample_signals = {cls: loader.get_class_samples(cls, n_samples=1)[0] 
                      for cls in class_names}
    visualizer.plot_signal_comparison(
        sample_signals,
        save_name='signal_comparison.png'
    )
    
    # 6. Training curves
    print("  Generating training curves...")
    visualizer.plot_training_history(
        history,
        save_name='training_curves.png'
    )
    
    # 7. Confusion matrix
    print("  Generating confusion matrix...")
    visualizer.plot_confusion_matrix(
        eval_results['confusion_matrix'],
        data['class_names'],
        normalize=True,
        save_name='confusion_matrix.png'
    )
    
    # 8. ROC curves
    if 'roc_curves' in eval_results:
        print("  Generating ROC curves...")
        visualizer.plot_roc_curves(
            eval_results['roc_curves'],
            save_name='roc_curves.png'
        )
    
    # 9. Per-class metrics
    print("  Generating per-class metrics plot...")
    per_class_metrics = evaluator.get_summary_dict()['per_class_metrics']
    visualizer.plot_per_class_metrics(
        per_class_metrics,
        data['class_names'],
        save_name='per_class_metrics.png'
    )
    
    # 10. Summary dashboard
    print("  Generating summary dashboard...")
    visualizer.create_summary_dashboard(
        history,
        eval_results,
        data['class_names'],
        save_name='summary_dashboard.png'
    )
    
    print(f"\nAll visualizations saved to: {config['output_path']}/")

    
    # =========================================================================
    # STEP 8: SAMPLE PREDICTIONS AND FINAL OUTPUT
    # =========================================================================
    print("\n" + "-"*70)
    print("STEP 8: Sample Predictions and Final Output")
    print("-"*70)
    
    # Demonstrate predictions on sample signals
    print("\nSample Predictions:")
    print("-"*50)
    
    n_samples = min(10, len(data['X_test']))
    sample_indices = np.random.choice(len(data['X_test']), n_samples, replace=False)
    
    for idx in sample_indices:
        true_label = data['class_names'][data['y_test'][idx]]
        pred_label = data['class_names'][y_pred[idx]]
        confidence = y_proba[idx][y_pred[idx]]
        status = "✓" if true_label == pred_label else "✗"
        
        print(f"  Sample {idx}: True={true_label:<12} Pred={pred_label:<12} "
              f"Conf={confidence:.3f} {status}")
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "="*70)
    print("FINAL SUMMARY - ML-BASED SPECTRUM CLASSIFICATION IN 6G")
    print("="*70)
    
    print(f"""
Project: Intelligent Spectrum Sensing System
Application: AI-Driven Cognitive Radio for 6G Networks

Dataset:
  - Total samples: {analysis['dataset_info']['n_samples']}
  - Signal classes: {', '.join(class_names)}
  - Spectrogram size: {config['spectrogram_shape']}

Model Performance:
  - Test Accuracy: {eval_results['accuracy']:.4f} ({eval_results['accuracy']*100:.2f}%)
  - Precision (macro): {eval_results['precision_macro']:.4f}
  - Recall (macro): {eval_results['recall_macro']:.4f}
  - F1-Score (macro): {eval_results['f1_macro']:.4f}

Key Capabilities Demonstrated:
  1. Automatic signal classification from raw I/Q samples
  2. FFT and STFT-based frequency analysis
  3. Spectrogram-based feature representation
  4. CNN-based deep learning classification
  5. Real-time spectrum sensing potential

Relevance to 6G Networks:
  - Cognitive radio and dynamic spectrum access
  - AI-driven spectrum management
  - Interference detection and mitigation
  - Intelligent resource allocation
  - Autonomous network optimization

Output Files:
  - Model: {config['model_path']}/spectrum_classifier.keras
  - Visualizations: {config['output_path']}/
""")
    
    print("="*70)
    print("Spectrum Classification Complete!")
    print("="*70)
    
    return {
        'accuracy': eval_results['accuracy'],
        'precision': eval_results['precision_macro'],
        'recall': eval_results['recall_macro'],
        'f1_score': eval_results['f1_macro'],
        'class_names': data['class_names'],
        'model_path': model_save_path
    }


if __name__ == '__main__':
    results = main()
