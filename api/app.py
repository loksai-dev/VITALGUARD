"""
Flask REST API for ICU Anomaly Detection System

Endpoints:
- /api/predict: Single patient prediction
- /api/predict/batch: Batch predictions
- /api/stream: Real-time streaming endpoint
- /api/health: Health check
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.anomaly_detector import AnomalyDetectionSystem

app = Flask(__name__)
CORS(app)

# Global detection system (loaded on startup)
detection_system = None


def initialize_system(model_type: str = 'lstm', model_path: str = None):
    """Initialize the anomaly detection system"""
    global detection_system
    detection_system = AnomalyDetectionSystem(
        model_type=model_type,
        window_size=60,
        model_path=model_path
    )
    return detection_system


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': detection_system is not None,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Single patient prediction endpoint
    
    Expected JSON:
    {
        "patient_id": "PATIENT_001",
        "vitals": [
            {
                "timestamp": "2024-01-01T10:00:00",
                "heart_rate": 80,
                "systolic_bp": 120,
                "diastolic_bp": 70,
                "spo2": 98,
                "glucose": 100,
                "respiratory_rate": 16,
                "temperature": 98.6
            },
            ...
        ]
    }
    """
    if detection_system is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.json
        patient_id = data['patient_id']
        vitals_data = data['vitals']
        
        # Convert to DataFrame
        df = pd.DataFrame(vitals_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['patient_id'] = patient_id
        
        # Detect anomalies
        results = detection_system.detect_anomalies(df, patient_id)
        
        return jsonify({
            'patient_id': patient_id,
            'anomalies_detected': len(results),
            'results': results,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    """
    Batch prediction endpoint for multiple patients
    
    Expected JSON:
    {
        "patients": [
            {
                "patient_id": "PATIENT_001",
                "vitals": [...]
            },
            ...
        ]
    }
    """
    if detection_system is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.json
        patients = data['patients']
        
        all_results = []
        for patient_data in patients:
            patient_id = patient_data['patient_id']
            vitals_data = patient_data['vitals']
            
            df = pd.DataFrame(vitals_data)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['patient_id'] = patient_id
            
            results = detection_system.detect_anomalies(df, patient_id)
            
            all_results.append({
                'patient_id': patient_id,
                'anomalies_detected': len(results),
                'results': results
            })
        
        return jsonify({
            'total_patients': len(all_results),
            'results': all_results,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/api/stream', methods=['POST'])
def stream():
    """
    Real-time streaming endpoint (processes latest window only)
    
    Expected JSON:
    {
        "patient_id": "PATIENT_001",
        "vitals": [...]  # Full patient history
    }
    """
    if detection_system is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.json
        patient_id = data['patient_id']
        vitals_data = data['vitals']
        
        # Convert to DataFrame
        df = pd.DataFrame(vitals_data)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['patient_id'] = patient_id
        
        # Process real-time stream
        result = detection_system.process_realtime_stream(df, patient_id)
        
        if result is None:
            return jsonify({
                'patient_id': patient_id,
                'anomaly_detected': False,
                'timestamp': datetime.now().isoformat()
            })
        
        return jsonify({
            'patient_id': patient_id,
            'anomaly_detected': True,
            **result
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    # Initialize system (load model if available)
    model_path = os.getenv('MODEL_PATH', None)
    model_type = os.getenv('MODEL_TYPE', 'lstm')
    
    print(f"Initializing detection system with model_type={model_type}")
    initialize_system(model_type=model_type, model_path=model_path)
    
    # Run Flask app
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('DEBUG', 'False').lower() == 'true'
    
    print(f"Starting API server on port {port}")
    app.run(host='0.0.0.0', port=port, debug=debug)

