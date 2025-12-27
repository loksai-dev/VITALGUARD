"""
Autoencoder-based Anomaly Detection Model

Uses reconstruction error to detect anomalies
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple, Optional
import os


class AutoencoderAnomalyDetector:
    """Autoencoder for time-series anomaly detection"""
    
    def __init__(self, window_size: int = 60, n_features: int = 7,
                 encoding_dim: int = 32, dropout_rate: float = 0.2):
        """
        Args:
            window_size: Input sequence length
            n_features: Number of vital sign features
            encoding_dim: Dimension of encoded representation
            dropout_rate: Dropout rate
        """
        self.window_size = window_size
        self.n_features = n_features
        self.encoding_dim = encoding_dim
        self.dropout_rate = dropout_rate
        self.model = None
        self.threshold = None
        
    def build_model(self) -> keras.Model:
        """Build autoencoder architecture"""
        input_shape = (self.window_size, self.n_features)
        
        # Encoder
        encoder_input = layers.Input(shape=input_shape)
        x = layers.LSTM(64, return_sequences=True)(encoder_input)
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.LSTM(32, return_sequences=False)(x)
        encoded = layers.Dense(self.encoding_dim, activation='relu')(x)
        
        # Decoder
        decoded = layers.RepeatVector(self.window_size)(encoded)
        x = layers.LSTM(32, return_sequences=True)(decoded)
        x = layers.Dropout(self.dropout_rate)(x)
        x = layers.LSTM(64, return_sequences=True)(x)
        decoder_output = layers.TimeDistributed(
            layers.Dense(self.n_features, activation='linear')
        )(x)
        
        autoencoder = keras.Model(encoder_input, decoder_output)
        
        autoencoder.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='mse'
        )
        
        return autoencoder
    
    def train(self, X_train: np.ndarray, X_val: Optional[np.ndarray] = None,
              y_train: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
              epochs: int = 50, batch_size: int = 32, verbose: int = 1) -> dict:
        """
        Train the autoencoder on normal data
        
        Args:
            X_train: Training sequences
            X_val: Validation sequences
            y_train: Training labels (used to filter normal samples)
            y_val: Validation labels
        """
        if self.model is None:
            self.model = self.build_model()
        
        # Optionally filter to only normal samples for training
        if y_train is not None:
            X_train_normal = X_train[y_train == 0]
            if len(X_train_normal) > 0:
                X_train = X_train_normal
        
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
            X_train, X_train,  # Autoencoder: input = target
            validation_data=(X_val, X_val) if X_val is not None else None,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        # Set threshold based on reconstruction error (95th percentile of normal samples)
        if X_val is not None:
            val_reconstructions = self.model.predict(X_val, verbose=0)
            val_errors = np.mean(np.square(X_val - val_reconstructions), axis=(1, 2))
            
            if y_val is not None:
                normal_errors = val_errors[y_val == 0]
                if len(normal_errors) > 0:
                    self.threshold = np.percentile(normal_errors, 95)
                else:
                    self.threshold = np.percentile(val_errors, 95)
            else:
                self.threshold = np.percentile(val_errors, 95)
        else:
            train_reconstructions = self.model.predict(X_train, verbose=0)
            train_errors = np.mean(np.square(X_train - train_reconstructions), axis=(1, 2))
            self.threshold = np.percentile(train_errors, 95)
        
        return history.history
    
    def predict_reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Calculate reconstruction error (MSE) for each sample"""
        if self.model is None:
            raise ValueError("Model must be trained before prediction")
        
        reconstructions = self.model.predict(X, verbose=0)
        errors = np.mean(np.square(X - reconstructions), axis=(1, 2))
        return errors
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict anomaly scores (normalized reconstruction errors)"""
        errors = self.predict_reconstruction_error(X)
        # Normalize to [0, 1] range based on threshold
        if self.threshold is not None:
            scores = np.clip(errors / (self.threshold * 2), 0, 1)
        else:
            scores = errors
        return scores
    
    def predict_anomalies(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Predict binary anomaly labels based on reconstruction error"""
        errors = self.predict_reconstruction_error(X)
        threshold = threshold if threshold is not None else self.threshold
        if threshold is None:
            raise ValueError("Threshold must be set (train model or provide threshold)")
        return (errors >= threshold).astype(int)
    
    def save_model(self, filepath: str):
        """Save model to disk"""
        if self.model is None:
            raise ValueError("No model to save")
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        self.model.save(filepath)
        np.save(filepath.replace('.h5', '_threshold.npy'), self.threshold)
    
    def load_model(self, filepath: str):
        """Load model from disk"""
        self.model = keras.models.load_model(filepath)
        threshold_path = filepath.replace('.h5', '_threshold.npy')
        if os.path.exists(threshold_path):
            self.threshold = float(np.load(threshold_path))
        else:
            self.threshold = None

