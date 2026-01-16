"""
Model Training Module
Handles training pipeline, data preparation, and model optimization.
"""

import numpy as np
from typing import Tuple, Dict, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os


class TrainingPipeline:
    """Manages the complete training pipeline for spectrum classification."""
    
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.label_encoder = LabelEncoder()
        self.class_names = None
        self.training_history = None
    
    def prepare_data(self, signals: np.ndarray, labels: np.ndarray,
                     test_size: float = 0.2, val_size: float = 0.1) -> Dict:
        """
        Prepare data for training with train/val/test split.
        
        Args:
            signals: Input signals or spectrograms
            labels: String labels
            test_size: Fraction for test set
            val_size: Fraction for validation set
        
        Returns:
            Dictionary with split data
        """
        # Encode labels
        encoded_labels = self.label_encoder.fit_transform(labels)
        self.class_names = list(self.label_encoder.classes_)
        
        # First split: train+val and test
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            signals, encoded_labels,
            test_size=test_size,
            random_state=self.random_state,
            stratify=encoded_labels
        )
        
        # Second split: train and val
        val_fraction = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval, y_trainval,
            test_size=val_fraction,
            random_state=self.random_state,
            stratify=y_trainval
        )
        
        return {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test,
            'class_names': self.class_names,
            'n_classes': len(self.class_names)
        }
    
    def get_class_weights(self, y_train: np.ndarray) -> Dict[int, float]:
        """
        Compute class weights for imbalanced datasets.
        
        Args:
            y_train: Training labels
        
        Returns:
            Dictionary of class weights
        """
        from sklearn.utils.class_weight import compute_class_weight
        
        classes = np.unique(y_train)
        weights = compute_class_weight('balanced', classes=classes, y=y_train)
        
        return dict(zip(classes, weights))
    
    def augment_training_data(self, X_train: np.ndarray, y_train: np.ndarray,
                              augmentation_factor: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment training data.
        
        Args:
            X_train: Training spectrograms
            y_train: Training labels
            augmentation_factor: How many augmented samples per original
        
        Returns:
            Augmented data and labels
        """
        augmented_X = [X_train]
        augmented_y = [y_train]
        
        for _ in range(augmentation_factor - 1):
            # Random noise augmentation
            noise = np.random.normal(0, 0.05, X_train.shape)
            augmented_X.append(X_train + noise)
            augmented_y.append(y_train)
        
        return np.concatenate(augmented_X), np.concatenate(augmented_y)

    
    def train_model(self, model, data: Dict, epochs: int = 50,
                    batch_size: int = 32, use_class_weights: bool = True,
                    model_save_path: str = 'models/best_model.keras') -> Dict:
        """
        Train the model with prepared data.
        
        Args:
            model: SpectrumClassifier instance
            data: Dictionary from prepare_data()
            epochs: Number of training epochs
            batch_size: Batch size
            use_class_weights: Whether to use class weights
            model_save_path: Path to save best model
        
        Returns:
            Training history
        """
        # Ensure model directory exists
        os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
        
        class_weights = None
        if use_class_weights:
            class_weights = self.get_class_weights(data['y_train'])
        
        # Train model
        self.training_history = model.train(
            data['X_train'], data['y_train'],
            data['X_val'], data['y_val'],
            epochs=epochs,
            batch_size=batch_size,
            model_save_path=model_save_path
        )
        
        return self.training_history
    
    def cross_validate(self, model_class, X: np.ndarray, y: np.ndarray,
                       n_folds: int = 5) -> Dict:
        """
        Perform k-fold cross-validation.
        
        Args:
            model_class: Model class to instantiate
            X: Features
            y: Labels
            n_folds: Number of folds
        
        Returns:
            Cross-validation results
        """
        from sklearn.model_selection import StratifiedKFold
        
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, 
                              random_state=self.random_state)
        
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"\nFold {fold + 1}/{n_folds}")
            
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Create and train model
            model = model_class(
                input_shape=X.shape[1:],
                num_classes=len(np.unique(y))
            )
            
            model.train(X_train, y_train, X_val, y_val, epochs=30, batch_size=32)
            
            # Evaluate
            loss, accuracy = model.evaluate(X_val, y_val)
            fold_results.append({'fold': fold + 1, 'loss': loss, 'accuracy': accuracy})
        
        return {
            'fold_results': fold_results,
            'mean_accuracy': np.mean([r['accuracy'] for r in fold_results]),
            'std_accuracy': np.std([r['accuracy'] for r in fold_results])
        }
    
    def decode_labels(self, encoded_labels: np.ndarray) -> np.ndarray:
        """Decode numeric labels back to string labels."""
        return self.label_encoder.inverse_transform(encoded_labels)
    
    def get_training_summary(self) -> Dict:
        """Get summary of training results."""
        if self.training_history is None:
            return {}
        
        return {
            'final_train_accuracy': self.training_history['accuracy'][-1],
            'final_val_accuracy': self.training_history['val_accuracy'][-1],
            'final_train_loss': self.training_history['loss'][-1],
            'final_val_loss': self.training_history['val_loss'][-1],
            'best_val_accuracy': max(self.training_history['val_accuracy']),
            'epochs_trained': len(self.training_history['accuracy']),
            'class_names': self.class_names
        }
