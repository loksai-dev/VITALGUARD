# 🏥 ICU Early-Warning System

A comprehensive machine learning system for detecting abnormal patient conditions in ICU settings using synthetic vitals data. The system employs multiple anomaly detection models (LSTM, Autoencoder, Isolation Forest) to identify early signs of patient deterioration before critical failure.

## 📸 Screenshots

### Dashboard Overview
![Dashboard Overview](images/dashboard_overview.png)
*Main dashboard showing patient list, configuration panel, and real-time monitoring interface*

### Patient Vitals Timeline
![Vitals Timeline](images/vitals_timeline.png)
*Interactive vitals chart showing heart rate trends with anomaly detection capabilities*

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [ML Approach](#ml-approach)
- [Evaluation Metrics](#evaluation-metrics)
- [System Design](#system-design)
- [Project Structure](#project-structure)
- [Usage Examples](#usage-examples)
- [Tradeoffs & Considerations](#tradeoffs--considerations)
- [Real-World Relevance](#real-world-relevance)

## 🎯 Problem Statement

ICU patients require continuous monitoring to detect early signs of deterioration. Traditional monitoring relies on manual observation and simple threshold-based alerts, which can miss subtle patterns indicating patient decline. This system addresses:

- **Early Detection**: Identify abnormal patterns before critical failure
- **Multivariate Analysis**: Simultaneously monitor multiple vital signs:
  - Heart rate
  - Blood pressure (systolic/diastolic)
  - Oxygen saturation (SpO₂)
  - Blood glucose levels
  - Respiratory rate
  - Body temperature
- **Explainability**: Provide clear explanations for why alerts are triggered
- **Scalability**: Designed to scale from single ICU to multi-hospital deployments

## ✨ Features

### 🎨 Professional Dashboard
![Dashboard Features](images/dashboard_overview.png)
- **Interactive Interface**: Clean, white-themed healthcare-style dashboard
- Real-time vitals visualization with 7+ chart types
- Anomaly score timelines with threshold indicators
- Color-coded alert severity (Low/Medium/High/Critical)
- Patient list panel with comprehensive statistics
- Multiple visualization tabs for deep analysis

### 🤖 ML Models
- **LSTM-based Anomaly Detection**: Deep learning model for sequential pattern recognition
- **Autoencoder**: Unsupervised learning with reconstruction error
- **Isolation Forest**: Fast baseline model for comparison

### 📊 Data Generation
- Synthetic multivariate time-series data
- Realistic patient patterns:
  - Normal patients
  - Gradual deterioration
  - Sudden anomalies
- Noise and missing value simulation

### 📈 Visualization Capabilities

![Vitals Visualization](images/vitals_timeline.png)
*Interactive vitals timeline showing patient heart rate trends with hover tooltips*

- **Vitals Timeline**: Interactive line charts for all vital signs
- **Anomaly Scores**: Real-time anomaly detection timeline
- **Statistics**: Comprehensive statistical summaries
- **Correlations**: Heatmap showing relationships between vitals
- **Trends**: Moving average analysis
- **Distributions**: Histograms and box plots
- **Explanations**: Detailed anomaly explanations

### 🔍 Explainability
- Feature contribution analysis
- Trend deviation detection
- Human-readable explanations (e.g., "Heart rate + glucose rising abnormally for 20 minutes")

### 🔌 REST API
- `/api/predict`: Single patient prediction
- `/api/predict/batch`: Batch processing
- `/api/stream`: Real-time streaming endpoint
- `/api/health`: Health check

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Data Generation Layer                    │
│  (Synthetic ICU Vitals: Normal, Gradual, Sudden Anomalies)  │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    Preprocessing Layer                       │
│  (Missing Value Imputation, Normalization, Sliding Windows) │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
        ▼              ▼              ▼
┌─────────────┐ ┌─────────────┐ ┌─────────────┐
│    LSTM     │ │ Autoencoder │ │  Isolation  │
│   Model     │ │    Model    │ │   Forest    │
└──────┬──────┘ └──────┬──────┘ └──────┬──────┘
       │               │               │
       └───────────────┼───────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                   Inference & Explanation                    │
│  (Anomaly Scores, Thresholding, Feature Contributions)      │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┐
        │              │              │
        ▼              ▼              ▼
┌─────────────┐ ┌─────────────┐ ┌─────────────┐
│  Dashboard  │ │   REST API  │ │  Evaluation │
│ (Streamlit) │ │   (Flask)   │ │   Metrics   │
└─────────────┘ └─────────────┘ └─────────────┘
```

### Data Flow

1. **Data Generation**: Synthetic ICU vitals generated with various anomaly patterns
2. **Preprocessing**: 
   - Missing value imputation (KNN)
   - Feature normalization (StandardScaler)
   - Sliding window creation (60 timesteps, 1 stride)
3. **Model Training**: 
   - Train on normal patterns (or labeled data)
   - Set threshold based on validation set (95th percentile)
4. **Inference**:
   - Process patient data through sliding windows
   - Generate anomaly scores for each window
   - Apply threshold to flag anomalies
5. **Explanation**:
   - Calculate feature contributions
   - Detect trends in contributing vitals
   - Generate human-readable explanations
6. **Visualization**: Dashboard displays results with interactive charts

### Model Inference Pipeline

```
Patient Data → Preprocessing → Sliding Windows → Model Prediction → 
Anomaly Scores → Thresholding → Explanation Generation → Dashboard/API
```

### Scaling Strategy

**ICU Level**: Single instance handles all patients in one ICU
- ~50-100 patients
- Real-time streaming (5-minute intervals)
- Latency: <100ms per patient

**Hospital Level**: Distributed deployment
- Multiple instances by ICU/department
- Load balancer for API
- Centralized model serving
- Database for historical data

**Multi-Hospital**: Cloud-native architecture
- Kubernetes orchestration
- Auto-scaling based on load
- Model versioning and A/B testing
- Centralized monitoring and alerting

### Failure Handling

- **Model Failures**: Fallback to simpler model (Isolation Forest)
- **Data Quality Issues**: Missing value imputation, outlier detection
- **API Failures**: Health checks, graceful degradation
- **Model Drift**: Periodic retraining with new data

### Model Retraining Strategy

1. **Continuous Monitoring**: Track model performance metrics
2. **Data Collection**: Accumulate new patient data
3. **Trigger Retraining**: 
   - Weekly scheduled retraining
   - Performance degradation threshold (e.g., F1 < 0.8)
   - Significant data distribution shift
4. **A/B Testing**: Deploy new model alongside old model
5. **Gradual Rollout**: 10% → 50% → 100% traffic
6. **Rollback Plan**: Revert if performance degrades

## 📦 Installation

### Prerequisites

- Python 3.8+
- pip or conda

### Setup

1. **Clone the repository** (or navigate to project directory):
```bash
cd VITALGUARD
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Verify installation**:
```bash
python -c "import tensorflow, streamlit, flask; print('All dependencies installed!')"
```

## 🚀 Quick Start

### 1. Generate Data (Optional)

```bash
python data_generation/synthetic_data.py
```

This creates `data/synthetic_icu_data.csv` with synthetic patient vitals.

### 2. Train Models

Train all three models (LSTM, Autoencoder, Isolation Forest):

```bash
python train_models.py --epochs 50 --window-size 60
```

Models will be saved to `models/saved/` directory.

### 3. Launch Dashboard

Start the Streamlit dashboard:

```bash
streamlit run streamlit_app.py
```

Open your browser to `http://localhost:8501`

### 4. Start API Server

In a separate terminal:

```bash
cd api
python app.py
```

Or set environment variables:
```bash
export MODEL_PATH=models/saved/lstm_model.h5
export MODEL_TYPE=lstm
export PORT=5000
python api/app.py
```

## 🤖 ML Approach

### LSTM Model

- **Architecture**: 2-layer LSTM (128 → 64 units) with dropout
- **Output**: Binary classification (anomaly probability)
- **Training**: Supervised learning on labeled windows
- **Strengths**: Captures temporal dependencies, learns complex patterns
- **Weaknesses**: Requires labeled data, slower inference

### Autoencoder Model

- **Architecture**: LSTM encoder-decoder (64 → 32 → 64 units)
- **Output**: Reconstruction error (higher = more anomalous)
- **Training**: Unsupervised learning on normal patterns
- **Strengths**: No labels needed, good at detecting novel patterns
- **Weaknesses**: May miss subtle anomalies, threshold selection critical

### Isolation Forest

- **Architecture**: Ensemble of isolation trees
- **Output**: Anomaly score (decision function)
- **Training**: Unsupervised, uses last timestep of each window
- **Strengths**: Fast, interpretable, good baseline
- **Weaknesses**: Doesn't leverage temporal structure, simpler patterns only

### Model Selection Guide

- **For Production**: LSTM (best accuracy) or Autoencoder (no labels needed)
- **For Prototyping**: Isolation Forest (fastest training/inference)
- **For Comparison**: Train all three and select based on metrics

## 📊 Evaluation Metrics

The system evaluates models using:

- **Precision**: Proportion of predicted anomalies that are true anomalies
- **Recall**: Proportion of true anomalies that are detected
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve (higher = better discrimination)
- **PR-AUC**: Area under Precision-Recall curve (better for imbalanced data)
- **Detection Latency**: Time between true anomaly start and detection (minutes)

### Expected Performance

Based on synthetic data evaluation:
- **LSTM**: F1 ~0.85-0.90, ROC-AUC ~0.90-0.95
- **Autoencoder**: F1 ~0.75-0.85, ROC-AUC ~0.85-0.90
- **Isolation Forest**: F1 ~0.65-0.75, ROC-AUC ~0.75-0.85

## 📁 Project Structure

```
VITALGUARD/
│
├── data_generation/
│   ├── __init__.py
│   └── synthetic_data.py          # Synthetic ICU data generation
│
├── preprocessing/
│   ├── __init__.py
│   └── data_preprocessor.py       # Data preprocessing pipeline
│
├── models/
│   ├── __init__.py
│   ├── lstm_anomaly.py            # LSTM anomaly detector
│   ├── autoencoder.py             # Autoencoder anomaly detector
│   └── isolation_forest.py        # Isolation Forest baseline
│
├── inference/
│   ├── __init__.py
│   ├── anomaly_detector.py        # Main inference orchestrator
│   └── explainability.py          # Explanation generation
│
├── evaluation/
│   ├── __init__.py
│   └── model_evaluator.py         # Model evaluation metrics
│
├── api/
│   ├── __init__.py
│   └── app.py                     # Flask REST API
│
├── train_models.py                # Training script
├── streamlit_app.py               # Dashboard application
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 💻 Usage Examples

### Python API Usage

```python
from inference.anomaly_detector import AnomalyDetectionSystem
import pandas as pd

# Initialize system
system = AnomalyDetectionSystem(
    model_type='lstm',
    model_path='models/saved/lstm_model.h5'
)

# Load patient data
patient_data = pd.read_csv('data/synthetic_icu_data.csv')

# Detect anomalies
results = system.detect_anomalies(patient_data, patient_id='PATIENT_001')

# Print results
for result in results:
    print(f"Time: {result['timestamp']}")
    print(f"Score: {result['anomaly_score']:.3f}")
    print(f"Explanation: {result['explanation']['explanation_text']}")
```

### REST API Usage

```bash
# Single prediction
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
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
      }
    ]
  }'

# Health check
curl http://localhost:5000/api/health
```

## ⚖️ Tradeoffs & Considerations

### Model Tradeoffs

| Model | Accuracy | Speed | Labels Needed | Interpretability |
|-------|----------|-------|---------------|------------------|
| LSTM | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | Yes | ⭐⭐⭐ |
| Autoencoder | ⭐⭐⭐⭐ | ⭐⭐⭐ | No | ⭐⭐ |
| Isolation Forest | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | No | ⭐⭐⭐⭐ |

### Design Decisions

1. **Sliding Window Approach**: 60 timesteps (5 hours at 5-min intervals)
   - Tradeoff: Longer windows = more context but slower response
   - Chosen: Balance between detection speed and accuracy

2. **Threshold Selection**: 95th percentile of normal samples
   - Tradeoff: Lower threshold = more false positives, higher = more false negatives
   - Chosen: Conservative threshold for healthcare (better to flag early)

3. **Feature Engineering**: Raw vitals + normalization
   - Tradeoff: More features = better detection but complexity
   - Chosen: Keep simple, let models learn patterns

4. **Real-time vs Batch**: Both modes supported
   - Tradeoff: Real-time = faster alerts, batch = better efficiency
   - Chosen: Real-time for active monitoring, batch for historical analysis

### Limitations

- **Synthetic Data**: Trained on synthetic data; real-world performance may differ
- **Model Generalization**: May need fine-tuning for different patient populations
- **Threshold Tuning**: Requires domain expertise and validation data
- **Explainability**: Feature contributions are approximate; not causal explanations
- **Scalability**: Current implementation single-threaded; needs optimization for scale

## 🌍 Real-World Relevance

### Clinical Applications

1. **Early Warning Scores**: Augment traditional EWS (e.g., NEWS, MEWS) with ML
2. **Sepsis Detection**: Early identification of sepsis through vital sign patterns
3. **Cardiac Events**: Detect arrhythmias and hemodynamic instability
4. **Respiratory Distress**: Identify respiratory failure before desaturation
5. **Hypoglycemia/Hyperglycemia**: Monitor glucose trends in diabetic patients

### Deployment Considerations

- **Regulatory**: FDA approval needed for medical devices (classification depends on use)
- **Integration**: HL7/FHIR integration with EMR systems
- **Privacy**: HIPAA compliance, data encryption, audit logs
- **Validation**: Clinical validation studies with real patient data
- **User Training**: Healthcare staff training on system interpretation

### Future Enhancements

- **Multi-modal Data**: Include lab results, medications, imaging
- **Patient-Specific Models**: Personalized baselines per patient
- **Active Learning**: Continuous improvement with clinician feedback
- **Causal Inference**: Move beyond correlation to causal relationships
- **Federated Learning**: Train across hospitals without sharing data

## 📄 License

This project is for educational/research purposes. For clinical use, ensure proper validation and regulatory approval.

## 🤝 Contributing

Contributions welcome! Please ensure code follows existing style and includes tests.

## 📧 Contact

For questions or issues, please open an issue on the repository.

---

**⚠️ Important**: This system uses synthetic data and is not validated for clinical use. Always consult healthcare professionals for medical decisions.

