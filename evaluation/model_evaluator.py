"""
Model Evaluation Module

Evaluates anomaly detection models using:
- Precision / Recall
- ROC-AUC
- Detection latency
- F1 Score
- Confusion Matrix
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    average_precision_score
)
import time


class ModelEvaluator:
    """Evaluate anomaly detection models"""
    
    def __init__(self):
        self.results = {}
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                         y_scores: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        Calculate evaluation metrics
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_scores: Anomaly scores (probabilities)
        
        Returns:
            Dictionary of metrics
        """
        metrics = {}
        
        # Basic classification metrics
        metrics['precision'] = float(precision_score(y_true, y_pred, zero_division=0))
        metrics['recall'] = float(recall_score(y_true, y_pred, zero_division=0))
        metrics['f1_score'] = float(f1_score(y_true, y_pred, zero_division=0))
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        if cm.size == 4:
            metrics['true_positives'] = int(cm[1, 1])
            metrics['false_positives'] = int(cm[0, 1])
            metrics['true_negatives'] = int(cm[0, 0])
            metrics['false_negatives'] = int(cm[1, 0])
        else:
            metrics['true_positives'] = 0
            metrics['false_positives'] = 0
            metrics['true_negatives'] = 0
            metrics['false_negatives'] = 0
        
        # ROC-AUC and PR-AUC (if scores provided)
        if y_scores is not None:
            try:
                metrics['roc_auc'] = float(roc_auc_score(y_true, y_scores))
            except ValueError:
                metrics['roc_auc'] = 0.0
            
            try:
                metrics['pr_auc'] = float(average_precision_score(y_true, y_scores))
            except ValueError:
                metrics['pr_auc'] = 0.0
        
        return metrics
    
    def calculate_detection_latency(self, timestamps: np.ndarray,
                                   y_true: np.ndarray,
                                   y_pred: np.ndarray,
                                   timestamp_col: str = 'timestamp') -> Dict[str, float]:
        """
        Calculate detection latency (time between true anomaly start and detection)
        
        Args:
            timestamps: Array of timestamps
            y_true: Ground truth labels
            y_pred: Predicted labels
            timestamp_col: Name of timestamp column (if DataFrame provided)
        
        Returns:
            Dictionary with latency statistics
        """
        if isinstance(timestamps, pd.Series) or isinstance(timestamps, pd.DataFrame):
            if isinstance(timestamps, pd.DataFrame):
                timestamps = timestamps[timestamp_col]
            timestamps = pd.to_datetime(timestamps).values
        
        latencies = []
        current_anomaly_start = None
        
        for i in range(len(y_true)):
            # Detect start of true anomaly
            if y_true[i] == 1 and (i == 0 or y_true[i-1] == 0):
                current_anomaly_start = timestamps[i]
            
            # Detect when we correctly predicted anomaly
            if current_anomaly_start is not None and y_pred[i] == 1 and y_true[i] == 1:
                latency = (timestamps[i] - current_anomaly_start).astype('timedelta64[m]').astype(float)
                latencies.append(latency)
                current_anomaly_start = None  # Reset after detection
        
        if len(latencies) == 0:
            return {
                'mean_latency_minutes': 0.0,
                'median_latency_minutes': 0.0,
                'min_latency_minutes': 0.0,
                'max_latency_minutes': 0.0,
                'std_latency_minutes': 0.0
            }
        
        latencies = np.array(latencies)
        
        return {
            'mean_latency_minutes': float(np.mean(latencies)),
            'median_latency_minutes': float(np.median(latencies)),
            'min_latency_minutes': float(np.min(latencies)),
            'max_latency_minutes': float(np.max(latencies)),
            'std_latency_minutes': float(np.std(latencies)),
            'n_detections': len(latencies)
        }
    
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray,
                      y_scores: Optional[np.ndarray] = None,
                      timestamps: Optional[np.ndarray] = None,
                      model_name: str = 'model') -> Dict[str, any]:
        """
        Complete model evaluation
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_scores: Anomaly scores
            timestamps: Timestamps for latency calculation
            model_name: Name of the model
        
        Returns:
            Complete evaluation results
        """
        results = {
            'model_name': model_name,
            'metrics': self.calculate_metrics(y_true, y_pred, y_scores)
        }
        
        # Add latency if timestamps provided
        if timestamps is not None:
            results['latency'] = self.calculate_detection_latency(
                timestamps, y_true, y_pred
            )
        
        # Classification report
        results['classification_report'] = classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        )
        
        return results
    
    def compare_models(self, results_list: List[Dict[str, any]]) -> pd.DataFrame:
        """
        Compare multiple models side-by-side
        
        Args:
            results_list: List of evaluation result dictionaries
        
        Returns:
            DataFrame comparing models
        """
        comparison_data = []
        
        for result in results_list:
            model_name = result['model_name']
            metrics = result['metrics']
            
            row = {
                'Model': model_name,
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score'],
                'ROC-AUC': metrics.get('roc_auc', 0.0),
                'PR-AUC': metrics.get('pr_auc', 0.0),
                'TP': metrics['true_positives'],
                'FP': metrics['false_positives'],
                'TN': metrics['true_negatives'],
                'FN': metrics['false_negatives']
            }
            
            # Add latency if available
            if 'latency' in result:
                row['Mean Latency (min)'] = result['latency']['mean_latency_minutes']
                row['Median Latency (min)'] = result['latency']['median_latency_minutes']
            
            comparison_data.append(row)
        
        return pd.DataFrame(comparison_data)
    
    def measure_inference_time(self, model, X: np.ndarray, n_runs: int = 100) -> Dict[str, float]:
        """
        Measure model inference time
        
        Args:
            model: Trained model with predict method
            X: Input data
            n_runs: Number of runs for averaging
        
        Returns:
            Timing statistics
        """
        times = []
        
        for _ in range(n_runs):
            start = time.time()
            _ = model.predict(X)
            end = time.time()
            times.append((end - start) * 1000)  # Convert to milliseconds
        
        times = np.array(times)
        
        return {
            'mean_time_ms': float(np.mean(times)),
            'median_time_ms': float(np.median(times)),
            'std_time_ms': float(np.std(times)),
            'min_time_ms': float(np.min(times)),
            'max_time_ms': float(np.max(times))
        }

