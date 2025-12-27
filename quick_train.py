"""
Quick training script - trains only Isolation Forest (fastest model)
for testing purposes
"""

import os
import sys

# Set UTF-8 encoding for Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_generation.synthetic_data import ICUDataGenerator
from preprocessing.data_preprocessor import DataPreprocessor
from models.isolation_forest import IsolationForestAnomalyDetector
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

print("="*60)
print("Quick Model Training (Isolation Forest)")
print("="*60)

# Generate data
print("\n[1/4] Generating synthetic data...")
generator = ICUDataGenerator()
dataset = generator.generate_dataset(n_normal=20, n_gradual=10, n_sudden=10, duration_hours=48)
print(f"Generated {len(dataset)} records for {dataset['patient_id'].nunique()} patients")

# Preprocess
print("\n[2/4] Preprocessing data...")
preprocessor = DataPreprocessor(window_size=60, stride=1)
X_all, y_all, _ = preprocessor.preprocess_all_data(dataset, fit_scaler=True)
print(f"Created {len(X_all)} windows")

# Simple train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
)

# Train Isolation Forest
print("\n[3/4] Training Isolation Forest model...")
model = IsolationForestAnomalyDetector()
model.train(X_train, y_train, X_test, y_test)

# Save model
print("\n[4/4] Saving model...")
os.makedirs('models/saved', exist_ok=True)
model.save_model('models/saved/isolation_forest_model.pkl')
print("[SUCCESS] Model saved to models/saved/isolation_forest_model.pkl")

print("\n" + "="*60)
print("[SUCCESS] Quick training complete!")
print("="*60)
print("\nYou can now use the dashboard with Isolation Forest model.")
print("In the sidebar, select 'isolation_forest' as the model type.")

