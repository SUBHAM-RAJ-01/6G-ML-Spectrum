"""
Model Evaluation Module
Implements comprehensive evaluation metrics and analysis.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)


class ModelEvaluator:
    """Comprehensive model evaluation for spectrum classification."""
    
    def __init__(self, class_names: List[str]):
        self.class_names = class_names
        self.n_classes = len(class_names)
        self.evaluation_results = {}
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                 y_proba: Optional[np.ndarray] = None) -> Dict:
        """
        Perform comprehensive evaluation.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities (optional)
        
        Returns:
            Dictionary of evaluation metrics
        """
        results = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'classification_report': classification_report(
                y_true, y_pred, 
                target_names=self.class_names,
                output_dict=True,
                zero_division=0
            )
        }
        
        # Per-class metrics
        results['per_class_precision'] = precision_score(
            y_true, y_pred, average=None, zero_division=0
        )
        results['per_class_recall'] = recall_score(
            y_true, y_pred, average=None, zero_division=0
        )
        results['per_class_f1'] = f1_score(
            y_true, y_pred, average=None, zero_division=0
        )
        
        # ROC and PR curves if probabilities available
        if y_proba is not None:
            results['roc_curves'] = self._compute_roc_curves(y_true, y_proba)
            results['pr_curves'] = self._compute_pr_curves(y_true, y_proba)
        
        self.evaluation_results = results
        return results
    
    def _compute_roc_curves(self, y_true: np.ndarray, 
                            y_proba: np.ndarray) -> Dict:
        """Compute ROC curves for each class."""
        roc_data = {}
        
        for i, class_name in enumerate(self.class_names):
            y_binary = (y_true == i).astype(int)
            fpr, tpr, thresholds = roc_curve(y_binary, y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            
            roc_data[class_name] = {
                'fpr': fpr,
                'tpr': tpr,
                'auc': roc_auc,
                'thresholds': thresholds
            }
        
        return roc_data
    
    def _compute_pr_curves(self, y_true: np.ndarray,
                           y_proba: np.ndarray) -> Dict:
        """Compute Precision-Recall curves for each class."""
        pr_data = {}
        
        for i, class_name in enumerate(self.class_names):
            y_binary = (y_true == i).astype(int)
            precision, recall, thresholds = precision_recall_curve(
                y_binary, y_proba[:, i]
            )
            ap = average_precision_score(y_binary, y_proba[:, i])
            
            pr_data[class_name] = {
                'precision': precision,
                'recall': recall,
                'ap': ap,
                'thresholds': thresholds
            }
        
        return pr_data

    
    def get_misclassified_samples(self, y_true: np.ndarray, y_pred: np.ndarray,
                                   X: Optional[np.ndarray] = None) -> Dict:
        """
        Identify misclassified samples.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            X: Input features (optional)
        
        Returns:
            Dictionary with misclassification information
        """
        misclassified_idx = np.where(y_true != y_pred)[0]
        
        result = {
            'indices': misclassified_idx,
            'true_labels': y_true[misclassified_idx],
            'predicted_labels': y_pred[misclassified_idx],
            'count': len(misclassified_idx),
            'error_rate': len(misclassified_idx) / len(y_true)
        }
        
        if X is not None:
            result['samples'] = X[misclassified_idx]
        
        # Confusion pairs
        confusion_pairs = {}
        for true_label, pred_label in zip(result['true_labels'], result['predicted_labels']):
            pair = (self.class_names[true_label], self.class_names[pred_label])
            confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1
        
        result['confusion_pairs'] = confusion_pairs
        
        return result
    
    def compute_confidence_metrics(self, y_true: np.ndarray,
                                   y_proba: np.ndarray) -> Dict:
        """
        Compute confidence-based metrics.
        
        Args:
            y_true: True labels
            y_proba: Prediction probabilities
        
        Returns:
            Confidence metrics
        """
        max_proba = np.max(y_proba, axis=1)
        y_pred = np.argmax(y_proba, axis=1)
        correct = y_true == y_pred
        
        return {
            'mean_confidence': np.mean(max_proba),
            'mean_confidence_correct': np.mean(max_proba[correct]) if np.any(correct) else 0,
            'mean_confidence_incorrect': np.mean(max_proba[~correct]) if np.any(~correct) else 0,
            'confidence_distribution': {
                'high_confidence': np.sum(max_proba > 0.9) / len(max_proba),
                'medium_confidence': np.sum((max_proba > 0.5) & (max_proba <= 0.9)) / len(max_proba),
                'low_confidence': np.sum(max_proba <= 0.5) / len(max_proba)
            }
        }
    
    def print_evaluation_summary(self):
        """Print formatted evaluation summary."""
        if not self.evaluation_results:
            print("No evaluation results available. Run evaluate() first.")
            return
        
        print("\n" + "="*60)
        print("SPECTRUM CLASSIFICATION EVALUATION SUMMARY")
        print("="*60)
        
        print(f"\nOverall Metrics:")
        print(f"  Accuracy:           {self.evaluation_results['accuracy']:.4f}")
        print(f"  Precision (macro):  {self.evaluation_results['precision_macro']:.4f}")
        print(f"  Recall (macro):     {self.evaluation_results['recall_macro']:.4f}")
        print(f"  F1-Score (macro):   {self.evaluation_results['f1_macro']:.4f}")
        
        print(f"\nPer-Class Performance:")
        print("-"*50)
        print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-"*50)
        
        for i, class_name in enumerate(self.class_names):
            print(f"{class_name:<15} "
                  f"{self.evaluation_results['per_class_precision'][i]:.4f}       "
                  f"{self.evaluation_results['per_class_recall'][i]:.4f}       "
                  f"{self.evaluation_results['per_class_f1'][i]:.4f}")
        
        print("\n" + "="*60)
    
    def get_summary_dict(self) -> Dict:
        """Get evaluation summary as dictionary."""
        if not self.evaluation_results:
            return {}
        
        return {
            'accuracy': self.evaluation_results['accuracy'],
            'precision': self.evaluation_results['precision_macro'],
            'recall': self.evaluation_results['recall_macro'],
            'f1_score': self.evaluation_results['f1_macro'],
            'per_class_metrics': {
                self.class_names[i]: {
                    'precision': self.evaluation_results['per_class_precision'][i],
                    'recall': self.evaluation_results['per_class_recall'][i],
                    'f1': self.evaluation_results['per_class_f1'][i]
                }
                for i in range(self.n_classes)
            }
        }
