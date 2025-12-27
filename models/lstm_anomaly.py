"""
LSTM-based Anomaly Detection Model

Uses LSTM to learn normal patterns and detect deviations
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple, Optional
import os


class LSTMAnomalyDetector:
    """LSTM model for time-series anomaly detection"""
    
    def __init__(self, window_size: int = 60, n_features: int = 7,
                 lstm_units: int = 128, dropout_rate: float = 0.2):
        """
        Args:
            window_size: Input sequence length
            n_features: Number of vital sign features
            lstm_units: Number of LSTM units
            dropout_rate: Dropout rate for regularization
        """
        self.window_size = window_size
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.model = None
        self.threshold = None
        
    def build_model(self) -> keras.Model:
        """Build LSTM architecture"""
        model = keras.Sequential([
            layers.LSTM(self.lstm_units, return_sequences=True,
                       input_shape=(self.window_size, self.n_features)),
            layers.Dropout(self.dropout_rate),
            layers.LSTM(self.lstm_units // 2, return_sequences=False),
            layers.Dropout(self.dropout_rate),
            layers.Dense(64, activation='relu'),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='sigmoid')  # Anomaly probability
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
              epochs: int = 50, batch_size: int = 32, verbose: int = 1) -> dict:
        """
        Train the LSTM model
        
        Args:
            X_train: Training sequences (n_samples, window_size, n_features)
            y_train: Training labels (n_samples,)
            X_val: Validation sequences
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
        """
        if self.model is None:
            self.model = self.build_model()
        
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val) if X_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        # Set threshold based on validation set (95th percentile of normal predictions)
        if X_val is not None:
            val_pred = self.model.predict(X_val, verbose=0).flatten()
            normal_pred = val_pred[y_val == 0]
            if len(normal_pred) > 0:
                self.threshold = np.percentile(normal_pred, 95)
            else:
                self.threshold = 0.5
        else:
            self.threshold = 0.5
        
        return history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomaly scores (probabilities)"""
        if self.model is None:
            raise ValueError("Model must be trained before prediction")
        return self.model.predict(X, verbose=0).flatten()
    
    def predict_anomalies(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Predict binary anomaly labels"""
        scores = self.predict(X)
        threshold = threshold if threshold is not None else self.threshold
        return (scores >= threshold).astype(int)
    
    def save_model(self, filepath: str):
        """Save model to disk"""
        if self.model is None:
            raise ValueError("No model to save")
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        self.model.save(filepath)
        # Save threshold
        np.save(filepath.replace('.h5', '_threshold.npy'), self.threshold)
    
    def load_model(self, filepath: str):
        """Load model from disk"""
        self.model = keras.models.load_model(filepath)
        threshold_path = filepath.replace('.h5', '_threshold.npy')
        if os.path.exists(threshold_path):
            self.threshold = float(np.load(threshold_path))
        else:
            self.threshold = 0.5

