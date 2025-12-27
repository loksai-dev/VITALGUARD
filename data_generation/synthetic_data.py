"""
Synthetic ICU Vitals Data Generator

Generates realistic multivariate time-series data for ICU patients including:
- Normal patients
- Gradual deterioration patterns
- Sudden anomalies
- Noise and missing values
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
import random
import os


class ICUDataGenerator:
    """Generate synthetic ICU patient vitals data"""
    
    def __init__(self, random_seed: int = 42):
        np.random.seed(random_seed)
        random.seed(random_seed)
        
        # Normal ranges for ICU vitals (mean, std, min, max)
        self.vital_ranges = {
            'heart_rate': {'mean': 80, 'std': 10, 'min': 60, 'max': 100},
            'systolic_bp': {'mean': 120, 'std': 15, 'min': 90, 'max': 140},
            'diastolic_bp': {'mean': 70, 'std': 10, 'min': 50, 'max': 90},
            'spo2': {'mean': 98, 'std': 2, 'min': 95, 'max': 100},
            'glucose': {'mean': 100, 'std': 15, 'min': 70, 'max': 140},
            'respiratory_rate': {'mean': 16, 'std': 3, 'min': 12, 'max': 20},
            'temperature': {'mean': 98.6, 'std': 0.5, 'min': 97.5, 'max': 99.5}
        }
        
    def generate_normal_patient(self, patient_id: str, duration_hours: int = 48, 
                                 sampling_interval_min: int = 5) -> pd.DataFrame:
        """Generate normal patient vitals with small variations"""
        n_samples = (duration_hours * 60) // sampling_interval_min
        
        data = {
            'patient_id': [patient_id] * n_samples,
            'timestamp': pd.date_range(
                start=datetime.now() - timedelta(hours=duration_hours),
                periods=n_samples,
                freq=f'{sampling_interval_min}min'
            )
        }
        
        for vital, params in self.vital_ranges.items():
            # Generate with autocorrelation (realistic smoothness)
            values = []
            current = params['mean']
            for _ in range(n_samples):
                # Random walk with mean reversion
                change = np.random.normal(0, params['std'] * 0.3)
                current = current + change
                # Mean reversion
                current = 0.95 * current + 0.05 * params['mean']
                # Clip to reasonable bounds
                current = np.clip(current, params['min'], params['max'])
                values.append(current)
            
            data[vital] = values
            data[f'{vital}_anomaly'] = [0] * n_samples  # Normal = 0
        
        return pd.DataFrame(data)
    
    def generate_gradual_deterioration(self, patient_id: str, duration_hours: int = 48,
                                       deterioration_start_hour: int = 24,
                                       sampling_interval_min: int = 5) -> pd.DataFrame:
        """Generate patient with gradual deterioration pattern"""
        n_samples = (duration_hours * 60) // sampling_interval_min
        deterioration_start_idx = (deterioration_start_hour * 60) // sampling_interval_min
        
        data = {
            'patient_id': [patient_id] * n_samples,
            'timestamp': pd.date_range(
                start=datetime.now() - timedelta(hours=duration_hours),
                periods=n_samples,
                freq=f'{sampling_interval_min}min'
            )
        }
        
        # Anomaly labels
        anomaly_labels = [0] * n_samples
        
        for vital, params in self.vital_ranges.items():
            values = []
            current = params['mean']
            
            # Determine deterioration direction (some vitals go up, some down)
            if vital in ['spo2', 'diastolic_bp', 'systolic_bp']:
                direction = -1  # Decrease is bad
                severity_mult = 2.0
            elif vital in ['heart_rate', 'respiratory_rate', 'glucose', 'temperature']:
                direction = 1  # Increase is bad
                severity_mult = 1.5
            else:
                direction = 0
                severity_mult = 1.0
            
            for i in range(n_samples):
                if i < deterioration_start_idx:
                    # Normal period
                    change = np.random.normal(0, params['std'] * 0.3)
                    current = current + change
                    current = 0.95 * current + 0.05 * params['mean']
                else:
                    # Gradual deterioration
                    progress = (i - deterioration_start_idx) / (n_samples - deterioration_start_idx)
                    # Exponential deterioration
                    deterioration_rate = severity_mult * params['std'] * (1 + progress * 2)
                    change = np.random.normal(
                        direction * deterioration_rate * 0.5,
                        params['std'] * 0.3
                    )
                    current = current + change
                    anomaly_labels[i] = 1
                
                current = np.clip(current, params['min'] * 0.7, params['max'] * 1.3)
                values.append(current)
            
            data[vital] = values
            data[f'{vital}_anomaly'] = [0] * n_samples  # Individual vital anomaly
        
        data['anomaly'] = anomaly_labels
        return pd.DataFrame(data)
    
    def generate_sudden_anomaly(self, patient_id: str, duration_hours: int = 48,
                                anomaly_start_hour: int = 30, anomaly_duration_min: int = 60,
                                sampling_interval_min: int = 5) -> pd.DataFrame:
        """Generate patient with sudden spike/anomaly"""
        n_samples = (duration_hours * 60) // sampling_interval_min
        anomaly_start_idx = (anomaly_start_hour * 60) // sampling_interval_min
        anomaly_end_idx = anomaly_start_idx + (anomaly_duration_min // sampling_interval_min)
        
        data = {
            'patient_id': [patient_id] * n_samples,
            'timestamp': pd.date_range(
                start=datetime.now() - timedelta(hours=duration_hours),
                periods=n_samples,
                freq=f'{sampling_interval_min}min'
            )
        }
        
        anomaly_labels = [0] * n_samples
        
        for vital, params in self.vital_ranges.items():
            values = []
            current = params['mean']
            
            # Random vital to have sudden change
            if np.random.random() > 0.5:  # 50% chance for each vital
                direction = np.random.choice([-1, 1])
                anomaly_magnitude = params['std'] * np.random.uniform(2, 4)
            else:
                direction = 0
                anomaly_magnitude = 0
            
            for i in range(n_samples):
                if anomaly_start_idx <= i < anomaly_end_idx and direction != 0:
                    # Sudden anomaly period
                    change = np.random.normal(
                        direction * anomaly_magnitude,
                        params['std'] * 0.5
                    )
                    current = current + change
                    anomaly_labels[i] = 1
                else:
                    # Normal period
                    change = np.random.normal(0, params['std'] * 0.3)
                    current = current + change
                    current = 0.95 * current + 0.05 * params['mean']
                
                current = np.clip(current, params['min'] * 0.6, params['max'] * 1.4)
                values.append(current)
            
            data[vital] = values
            data[f'{vital}_anomaly'] = [0] * n_samples
        
        data['anomaly'] = anomaly_labels
        return pd.DataFrame(data)
    
    def add_noise_and_missing(self, df: pd.DataFrame, missing_rate: float = 0.02,
                              noise_level: float = 0.05) -> pd.DataFrame:
        """Add realistic noise and missing values"""
        df = df.copy()
        
        # Add noise to numeric columns
        vital_cols = [col for col in df.columns if col not in 
                     ['patient_id', 'timestamp', 'anomaly'] and not col.endswith('_anomaly')]
        
        for col in vital_cols:
            if df[col].dtype in [np.float64, np.float32, np.int64]:
                noise = np.random.normal(0, noise_level * df[col].std(), len(df))
                df[col] = df[col] + noise
                
                # Add missing values
                missing_mask = np.random.random(len(df)) < missing_rate
                df.loc[missing_mask, col] = np.nan
        
        return df
    
    def generate_dataset(self, n_normal: int = 20, n_gradual: int = 10, 
                        n_sudden: int = 10, duration_hours: int = 48,
                        add_noise: bool = True) -> pd.DataFrame:
        """Generate complete dataset with mixed patient types"""
        dfs = []
        
        # Normal patients
        for i in range(n_normal):
            patient_id = f"PATIENT_NORMAL_{i+1:03d}"
            df = self.generate_normal_patient(patient_id, duration_hours)
            df['anomaly'] = 0
            dfs.append(df)
        
        # Gradual deterioration patients
        for i in range(n_gradual):
            patient_id = f"PATIENT_GRADUAL_{i+1:03d}"
            start_hour = np.random.randint(12, duration_hours - 12)
            df = self.generate_gradual_deterioration(
                patient_id, duration_hours, start_hour
            )
            dfs.append(df)
        
        # Sudden anomaly patients
        for i in range(n_sudden):
            patient_id = f"PATIENT_SUDDEN_{i+1:03d}"
            start_hour = np.random.randint(12, duration_hours - 4)
            duration = np.random.randint(30, 120)
            df = self.generate_sudden_anomaly(
                patient_id, duration_hours, start_hour, duration
            )
            dfs.append(df)
        
        # Combine all data
        full_df = pd.concat(dfs, ignore_index=True)
        
        if add_noise:
            full_df = self.add_noise_and_missing(full_df)
        
        return full_df.sort_values(['patient_id', 'timestamp']).reset_index(drop=True)


if __name__ == "__main__":
    # Test data generation
    generator = ICUDataGenerator()
    dataset = generator.generate_dataset(n_normal=5, n_gradual=3, n_sudden=2)
    print(f"Generated dataset shape: {dataset.shape}")
    print(f"Anomaly rate: {dataset['anomaly'].mean():.2%}")
    print("\nSample data:")
    print(dataset.head(10))
    
    # Save sample
    os.makedirs('data', exist_ok=True)
    output_path = 'data/synthetic_icu_data.csv'
    dataset.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")

