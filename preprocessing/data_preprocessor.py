"""
Data Preprocessing Module

Handles:
- Missing value imputation
- Feature scaling/normalization
- Sliding window creation for time-series models
- Feature engineering
"""

import numpy as np
import pandas as pd
from typing import Tuple, List, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import KNNImputer


class DataPreprocessor:
    """Preprocess ICU vitals data for ML models"""
    
    def __init__(self, window_size: int = 60, stride: int = 1, 
                 scaler_type: str = 'standard'):
        """
        Args:
            window_size: Number of timesteps in sliding window (in samples)
            stride: Step size for sliding window
            scaler_type: 'standard' or 'minmax'
        """
        self.window_size = window_size
        self.stride = stride
        self.scaler_type = scaler_type
        self.scaler = StandardScaler() if scaler_type == 'standard' else MinMaxScaler()
        self.imputer = KNNImputer(n_neighbors=5)
        self.feature_names = None
        self.is_fitted = False
        
    def get_vital_columns(self, df: pd.DataFrame) -> List[str]:
        """Extract vital sign column names"""
        exclude_cols = ['patient_id', 'timestamp', 'anomaly']
        exclude_cols += [col for col in df.columns if col.endswith('_anomaly')]
        return [col for col in df.columns if col not in exclude_cols]
    
    def impute_missing_values(self, df: pd.DataFrame, 
                             method: str = 'knn') -> pd.DataFrame:
        """Impute missing values in vital signs"""
        df = df.copy()
        vital_cols = self.get_vital_columns(df)
        
        if method == 'knn':
            if not self.is_fitted:
                df[vital_cols] = self.imputer.fit_transform(df[vital_cols])
            else:
                df[vital_cols] = self.imputer.transform(df[vital_cols])
        elif method == 'forward_fill':
            df[vital_cols] = df[vital_cols].fillna(method='ffill').fillna(method='bfill')
        elif method == 'mean':
            for col in vital_cols:
                df[col] = df[col].fillna(df[col].mean())
        
        return df
    
    def normalize_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Normalize vital signs"""
        df = df.copy()
        vital_cols = self.get_vital_columns(df)
        self.feature_names = vital_cols
        
        if fit:
            df[vital_cols] = self.scaler.fit_transform(df[vital_cols])
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ValueError("Scaler must be fitted before transform")
            df[vital_cols] = self.scaler.transform(df[vital_cols])
        
        return df
    
    def create_sliding_windows(self, df: pd.DataFrame, 
                              patient_id: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sliding windows for time-series models
        
        Returns:
            X: Array of shape (n_windows, window_size, n_features)
            y: Array of shape (n_windows,) - anomaly labels (1 if any point in window is anomalous)
        """
        if patient_id:
            patient_data = df[df['patient_id'] == patient_id].copy()
        else:
            patient_data = df.copy()
        
        patient_data = patient_data.sort_values('timestamp')
        vital_cols = self.get_vital_columns(patient_data)
        
        if 'anomaly' not in patient_data.columns:
            raise ValueError("Data must contain 'anomaly' column")
        
        # Extract features and labels
        X_data = patient_data[vital_cols].values
        y_data = patient_data['anomaly'].values
        
        # Create sliding windows
        X_windows = []
        y_windows = []
        
        for i in range(0, len(X_data) - self.window_size + 1, self.stride):
            window = X_data[i:i + self.window_size]
            window_labels = y_data[i:i + self.window_size]
            
            # Label window as anomalous if any point is anomalous
            window_label = 1 if np.any(window_labels == 1) else 0
            
            X_windows.append(window)
            y_windows.append(window_label)
        
        return np.array(X_windows), np.array(y_windows)
    
    def preprocess_patient_data(self, df: pd.DataFrame, 
                               patient_id: str,
                               fit_scaler: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Complete preprocessing pipeline for a single patient"""
        patient_df = df[df['patient_id'] == patient_id].copy()
        patient_df = patient_df.sort_values('timestamp')
        
        # Impute missing values
        patient_df = self.impute_missing_values(patient_df)
        
        # Normalize
        patient_df = self.normalize_features(patient_df, fit=fit_scaler)
        
        # Create windows
        X, y = self.create_sliding_windows(patient_df, patient_id=patient_id)
        
        return X, y
    
    def preprocess_all_data(self, df: pd.DataFrame, 
                           fit_scaler: bool = True) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Preprocess entire dataset"""
        df = df.copy()
        
        # Impute missing values
        df = self.impute_missing_values(df)
        
        # Normalize
        df = self.normalize_features(df, fit=fit_scaler)
        
        # Create windows for all patients
        all_X = []
        all_y = []
        patient_ids_list = []
        
        for patient_id in df['patient_id'].unique():
            patient_df = df[df['patient_id'] == patient_id].sort_values('timestamp')
            X, y = self.create_sliding_windows(patient_df, patient_id=patient_id)
            
            all_X.append(X)
            all_y.append(y)
            patient_ids_list.extend([patient_id] * len(X))
        
        X_all = np.concatenate(all_X, axis=0)
        y_all = np.concatenate(all_y, axis=0)
        
        return X_all, y_all, patient_ids_list
    
    def get_feature_importance_names(self) -> List[str]:
        """Get names of features for explainability"""
        return self.feature_names if self.feature_names else []

