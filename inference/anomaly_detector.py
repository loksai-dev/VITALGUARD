"""
Anomaly Detection Inference Module

Orchestrates model inference and explanation generation
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.lstm_anomaly import LSTMAnomalyDetector
from models.autoencoder import AutoencoderAnomalyDetector
from models.isolation_forest import IsolationForestAnomalyDetector
from inference.explainability import AnomalyExplainer
from preprocessing.data_preprocessor import DataPreprocessor


class AnomalyDetectionSystem:
    """Complete anomaly detection system"""
    
    def __init__(self, model_type: str = 'lstm', window_size: int = 60,
                 model_path: Optional[str] = None):
        """
        Args:
            model_type: 'lstm', 'autoencoder', or 'isolation_forest'
            window_size: Window size for time-series models
            model_path: Path to saved model (optional)
        """
        self.model_type = model_type
        self.window_size = window_size
        self.preprocessor = DataPreprocessor(window_size=window_size)
        self.model = None
        self.explainer = None
        self.baseline_mean = None
        
        # Initialize model
        if model_type == 'lstm':
            self.model = LSTMAnomalyDetector(window_size=window_size, n_features=7)
        elif model_type == 'autoencoder':
            self.model = AutoencoderAnomalyDetector(window_size=window_size, n_features=7)
        elif model_type == 'isolation_forest':
            self.model = IsolationForestAnomalyDetector()
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Load model if path provided
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        # Try to load default model path if no path provided
        elif model_type == 'isolation_forest' and os.path.exists('models/saved/isolation_forest_model.pkl'):
            self.load_model('models/saved/isolation_forest_model.pkl')
        elif model_type == 'lstm' and os.path.exists('models/saved/lstm_model.h5'):
            self.load_model('models/saved/lstm_model.h5')
        elif model_type == 'autoencoder' and os.path.exists('models/saved/autoencoder_model.h5'):
            self.load_model('models/saved/autoencoder_model.h5')
    
    def load_model(self, model_path: str):
        """Load trained model"""
        self.model.load_model(model_path)
    
    def set_baseline(self, baseline_data: pd.DataFrame):
        """Set baseline normal data for explanations"""
        vital_cols = self.preprocessor.get_vital_columns(baseline_data)
        self.baseline_mean = baseline_data[vital_cols].mean().values
        
        # Initialize explainer
        self.explainer = AnomalyExplainer(vital_cols)
    
    def detect_anomalies(self, patient_data: pd.DataFrame, 
                        patient_id: str) -> List[Dict]:
        """
        Detect anomalies for a patient
        
        Returns:
            List of anomaly detection results with explanations
        """
        if self.explainer is None:
            # Initialize explainer with vital names
            vital_cols = self.preprocessor.get_vital_columns(patient_data)
            self.explainer = AnomalyExplainer(vital_cols)
            # Use patient data mean as baseline if not set
            self.baseline_mean = patient_data[vital_cols].mean().values
        
        # Preprocess patient data (fit scaler if not already fitted)
        X, _ = self.preprocessor.preprocess_patient_data(
            patient_data, patient_id, fit_scaler=not self.preprocessor.is_fitted
        )
        
        if len(X) == 0:
            return []
        
        # Get anomaly scores
        scores = self.model.predict(X)
        
        # Get anomaly predictions
        anomalies = self.model.predict_anomalies(X)
        
        # Generate explanations for anomalous windows
        results = []
        patient_df = patient_data[patient_data['patient_id'] == patient_id].sort_values('timestamp')
        
        for i, (score, is_anomaly) in enumerate(zip(scores, anomalies)):
            if is_anomaly or score > 0.4:  # Include high-score windows even if below threshold
                window_idx_start = i * self.preprocessor.stride
                window_idx_end = window_idx_start + self.window_size
                
                if window_idx_end <= len(patient_df):
                    window_data = patient_df.iloc[window_idx_start:window_idx_end]
                    timestamp = window_data['timestamp'].iloc[-1]  # Last timestamp in window
                    
                    # Get window data for explanation
                    vital_cols = self.preprocessor.get_vital_columns(patient_df)
                    window_array = window_data[vital_cols].values
                    
                    # Normalize window for explanation
                    if self.preprocessor.is_fitted:
                        window_array_normalized = self.preprocessor.scaler.transform(
                            window_data[vital_cols]
                        )
                    else:
                        window_array_normalized = window_array
                    
                    # Generate explanation
                    explanation = self.explainer.explain_window_anomaly(
                        window_array_normalized,
                        self.baseline_mean,
                        float(score),
                        self.window_size,
                        sampling_interval_min=5
                    )
                    
                    result = {
                        'patient_id': patient_id,
                        'timestamp': timestamp.isoformat() if hasattr(timestamp, 'isoformat') else str(timestamp),
                        'anomaly_score': float(score),
                        'is_anomaly': bool(is_anomaly),
                        'explanation': explanation
                    }
                    results.append(result)
        
        return results
    
    def process_realtime_stream(self, patient_data: pd.DataFrame, 
                               patient_id: str, 
                               last_n_samples: int = 100) -> Optional[Dict]:
        """
        Process real-time streaming data (latest window only)
        
        Args:
            patient_data: Full patient history
            patient_id: Patient ID
            last_n_samples: Minimum samples needed for detection
        """
        patient_df = patient_data[patient_data['patient_id'] == patient_id].sort_values('timestamp')
        
        if len(patient_df) < self.window_size:
            return None
        
        # Use only the latest window
        latest_window = patient_df.tail(self.window_size)
        
        # Preprocess
        vital_cols = self.preprocessor.get_vital_columns(latest_window)
        window_array = latest_window[vital_cols].values
        
        # Normalize
        if self.preprocessor.is_fitted:
            window_array_normalized = self.preprocessor.scaler.transform(
                latest_window[vital_cols]
            )
        else:
            window_array_normalized = window_array
        
        # Reshape for model (1, window_size, n_features)
        X = window_array_normalized.reshape(1, self.window_size, -1)
        
        # Predict
        score = self.model.predict(X)[0]
        is_anomaly = self.model.predict_anomalies(X)[0]
        
        if is_anomaly or score > 0.4:
            # Generate explanation
            if self.explainer is None:
                vital_cols = self.preprocessor.get_vital_columns(patient_df)
                self.explainer = AnomalyExplainer(vital_cols)
                self.baseline_mean = patient_df[vital_cols].mean().values
            
            explanation = self.explainer.explain_window_anomaly(
                window_array_normalized,
                self.baseline_mean,
                float(score),
                self.window_size,
                sampling_interval_min=5
            )
            
            return {
                'patient_id': patient_id,
                'timestamp': latest_window['timestamp'].iloc[-1].isoformat(),
                'anomaly_score': float(score),
                'is_anomaly': bool(is_anomaly),
                'explanation': explanation,
                'vitals': latest_window[vital_cols].iloc[-1].to_dict()
            }
        
        return None

