"""
Training Script for ICU Anomaly Detection Models

Trains and evaluates all three models:
- LSTM
- Autoencoder
- Isolation Forest

Saves trained models and evaluation results.
"""

import numpy as np
import pandas as pd
import os
import sys
import argparse
from datetime import datetime
from sklearn.model_selection import train_test_split

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_generation.synthetic_data import ICUDataGenerator
from preprocessing.data_preprocessor import DataPreprocessor
from models.lstm_anomaly import LSTMAnomalyDetector
from models.autoencoder import AutoencoderAnomalyDetector
from models.isolation_forest import IsolationForestAnomalyDetector
from evaluation.model_evaluator import ModelEvaluator


def train_all_models(data_path: str = None, 
                     output_dir: str = 'models/saved',
                     window_size: int = 60,
                     epochs: int = 50,
                     batch_size: int = 32):
    """
    Train all anomaly detection models
    
    Args:
        data_path: Path to data CSV (if None, generates new data)
        output_dir: Directory to save trained models
        window_size: Window size for time-series models
        epochs: Number of training epochs for deep learning models
        batch_size: Batch size for training
    """
    
    print("="*60)
    print("ICU Anomaly Detection Model Training")
    print("="*60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Load or generate data
    if data_path and os.path.exists(data_path):
        print(f"\n[INFO] Loading data from {data_path}")
        dataset = pd.read_csv(data_path)
        dataset['timestamp'] = pd.to_datetime(dataset['timestamp'])
    else:
        print("\n[INFO] Generating synthetic ICU data...")
        generator = ICUDataGenerator()
        dataset = generator.generate_dataset(
            n_normal=30,
            n_gradual=15,
            n_sudden=15,
            duration_hours=48
        )
        # Save generated data
        data_path = 'data/synthetic_icu_data.csv'
        os.makedirs('data', exist_ok=True)
        dataset.to_csv(data_path, index=False)
        print(f"✅ Data saved to {data_path}")
    
    print(f"[DATA] Dataset shape: {dataset.shape}")
    print(f"[DATA] Patients: {dataset['patient_id'].nunique()}")
    print(f"[DATA] Anomaly rate: {dataset['anomaly'].mean():.2%}")
    
    # Preprocess data
    print("\n🔄 Preprocessing data...")
    preprocessor = DataPreprocessor(window_size=window_size, stride=1)
    
    # Split data by patient (stratified split)
    patient_ids = dataset['patient_id'].unique()
    patient_labels = dataset.groupby('patient_id')['anomaly'].max().values
    
    train_patients, test_patients = train_test_split(
        patient_ids, 
        test_size=0.2,
        random_state=42,
        stratify=patient_labels
    )
    
    train_data = dataset[dataset['patient_id'].isin(train_patients)]
    test_data = dataset[dataset['patient_id'].isin(test_patients)]
    
    # Further split train into train/val
    train_patients_split, val_patients_split = train_test_split(
        train_patients,
        test_size=0.2,
        random_state=42,
        stratify=dataset[dataset['patient_id'].isin(train_patients)].groupby('patient_id')['anomaly'].max().values
    )
    
    train_data_split = dataset[dataset['patient_id'].isin(train_patients_split)]
    val_data_split = dataset[dataset['patient_id'].isin(val_patients_split)]
    
    # Preprocess all splits
    print("  - Preprocessing training data...")
    X_train, y_train, _ = preprocessor.preprocess_all_data(train_data_split, fit_scaler=True)
    
    print("  - Preprocessing validation data...")
    X_val, y_val, _ = preprocessor.preprocess_all_data(val_data_split, fit_scaler=False)
    
    print("  - Preprocessing test data...")
    X_test, y_test, patient_ids_test = preprocessor.preprocess_all_data(test_data, fit_scaler=False)
    
    print(f"✅ Training windows: {len(X_train)}")
    print(f"✅ Validation windows: {len(X_val)}")
    print(f"✅ Test windows: {len(X_test)}")
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Get timestamps for latency calculation
    test_timestamps = []
    for patient_id in test_data['patient_id'].unique():
        patient_df = test_data[test_data['patient_id'] == patient_id].sort_values('timestamp')
        windows, _ = preprocessor.create_sliding_windows(patient_df, patient_id=patient_id)
        # Use end timestamp of each window
        for i in range(len(windows)):
            idx = i + window_size - 1
            if idx < len(patient_df):
                test_timestamps.append(patient_df['timestamp'].iloc[idx])
            else:
                test_timestamps.append(patient_df['timestamp'].iloc[-1])
    test_timestamps = pd.Series(test_timestamps[:len(y_test)])
    
    # Train each model
    models_to_train = [
        ('lstm', LSTMAnomalyDetector(window_size=window_size, n_features=X_train.shape[2])),
        ('autoencoder', AutoencoderAnomalyDetector(window_size=window_size, n_features=X_train.shape[2])),
        ('isolation_forest', IsolationForestAnomalyDetector())
    ]
    
    all_results = []
    
    for model_name, model in models_to_train:
        print(f"\n{'='*60}")
        print(f"[TRAINING] {model_name.upper()} model...")
        print(f"{'='*60}")
        
        try:
            # Train model
            if model_name == 'isolation_forest':
                print("  - Training Isolation Forest...")
                history = model.train(X_train, y_train, X_val, y_val)
            else:
                print(f"  - Training {model_name} (epochs={epochs})...")
                history = model.train(
                    X_train, y_train,
                    X_val, y_val,
                    epochs=epochs,
                    batch_size=batch_size,
                    verbose=1
                )
            
            # Make predictions on test set
            print("  - Making predictions...")
            y_pred = model.predict_anomalies(X_test)
            y_scores = model.predict(X_test)
            
            # Evaluate
            print("  - Evaluating model...")
            result = evaluator.evaluate_model(
                y_test, y_pred, y_scores,
                timestamps=test_timestamps,
                model_name=model_name
            )
            all_results.append(result)
            
            # Print metrics
            metrics = result['metrics']
            print(f"\n[RESULTS] {model_name.upper()}:")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  F1-Score: {metrics['f1_score']:.4f}")
            if 'roc_auc' in metrics:
                print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
            if 'latency' in result:
                print(f"  Mean Latency: {result['latency']['mean_latency_minutes']:.2f} minutes")
            
            # Save model
            if model_name in ['lstm', 'autoencoder']:
                model_path = os.path.join(output_dir, f'{model_name}_model.h5')
            else:
                model_path = os.path.join(output_dir, f'{model_name}_model.pkl')
            
            print(f"  - Saving model to {model_path}...")
            model.save_model(model_path)
            print(f"  [SUCCESS] Model saved!")
        
        except Exception as e:
            print(f"  [ERROR] Training {model_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Compare models
    print(f"\n{'='*60}")
    print("[COMPARISON] Model Comparison")
    print(f"{'='*60}")
    
    comparison_df = evaluator.compare_models(all_results)
    print(comparison_df.to_string(index=False))
    
    # Save comparison results
    comparison_path = 'results/model_comparison.csv'
    comparison_df.to_csv(comparison_path, index=False)
    print(f"\n[SUCCESS] Comparison saved to {comparison_path}")
    
    # Save detailed results
    import json
    results_path = 'results/training_results.json'
    with open(results_path, 'w') as f:
        # Convert numpy types to Python types for JSON serialization
        def convert_to_serializable(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            return obj
        
        serializable_results = convert_to_serializable(all_results)
        json.dump(serializable_results, f, indent=2)
    
    print(f"[SUCCESS] Detailed results saved to {results_path}")
    
    print(f"\n{'='*60}")
    print("[SUCCESS] Training complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ICU Anomaly Detection Models")
    parser.add_argument('--data', type=str, default=None, help='Path to data CSV file')
    parser.add_argument('--output-dir', type=str, default='models/saved', help='Output directory for models')
    parser.add_argument('--window-size', type=int, default=60, help='Window size for time-series models')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for training')
    
    args = parser.parse_args()
    
    train_all_models(
        data_path=args.data,
        output_dir=args.output_dir,
        window_size=args.window_size,
        epochs=args.epochs,
        batch_size=args.batch_size
    )

