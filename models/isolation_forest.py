"""
Isolation Forest Anomaly Detection (Baseline)

Simple but effective baseline model for comparison
"""

import numpy as np
from sklearn.ensemble import IsolationForest
from typing import Optional
import pickle
import os


class IsolationForestAnomalyDetector:
    """Isolation Forest for anomaly detection (baseline)"""
    
    def __init__(self, contamination: float = 0.1, n_estimators: int = 100,
                 random_state: int = 42):
        """
        Args:
            contamination: Expected proportion of anomalies
            n_estimators: Number of trees
            random_state: Random seed
        """
        self.contamination = contamination
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
        )
        self.threshold = None
        
    def train(self, X_train: np.ndarray, y_train: Optional[np.ndarray] = None,
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> dict:
        """
        Train Isolation Forest
        
        Note: Isolation Forest is unsupervised, so labels are optional
        """
        # Flatten time-series windows for Isolation Forest
        # Use last timestep or mean across window
        X_train_flat = X_train[:, -1, :]  # Use last timestep
        
        self.model.fit(X_train_flat)
        
        # Calculate threshold based on decision function
        if X_val is not None:
            X_val_flat = X_val[:, -1, :]
            scores = self.model.decision_function(X_val_flat)
            # Isolation Forest: lower scores = more anomalous
            # Set threshold at contamination percentile
            self.threshold = np.percentile(scores, self.contamination * 100)
        else:
            scores = self.model.decision_function(X_train_flat)
            self.threshold = np.percentile(scores, self.contamination * 100)
        
        return {'training_complete': True}
    
    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Get anomaly scores (decision function: lower = more anomalous)"""
        X_flat = X[:, -1, :]  # Use last timestep
        scores = self.model.decision_function(X_flat)
        # Normalize to [0, 1] where 1 = more anomalous
        scores_normalized = 1 / (1 + np.exp(scores))  # Sigmoid transformation
        return scores_normalized
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomaly scores (normalized)"""
        return self.predict_scores(X)
    
    def predict_anomalies(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Predict binary anomaly labels"""
        predictions = self.model.predict(X[:, -1, :])
        # Isolation Forest returns -1 for anomalies, 1 for normal
        return (predictions == -1).astype(int)
    
    def save_model(self, filepath: str):
        """Save model to disk"""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
        if self.threshold is not None:
            np.save(filepath.replace('.pkl', '_threshold.npy'), self.threshold)
    
    def load_model(self, filepath: str):
        """Load model from disk"""
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        threshold_path = filepath.replace('.pkl', '_threshold.npy')
        if os.path.exists(threshold_path):
            self.threshold = float(np.load(threshold_path))
        else:
            self.threshold = None

