# Quick Start Guide

## 🚀 Getting Started in 5 Minutes

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Generate Synthetic Data (Optional)

```bash
python data_generation/synthetic_data.py
```

This creates `data/synthetic_icu_data.csv` with patient vitals.

### Step 3: Train Models

Train all models (this may take 10-30 minutes depending on your hardware):

```bash
python train_models.py --epochs 50
```

Models will be saved to `models/saved/`.

### Step 4: Launch Dashboard

Open a terminal and run:

```bash
streamlit run streamlit_app.py
```

The dashboard will open at `http://localhost:8501`.

### Step 5: (Optional) Start API Server

In another terminal:

```bash
cd VITALGUARD
export MODEL_PATH=models/saved/lstm_model.h5
export MODEL_TYPE=lstm
python api/app.py
```

API will be available at `http://localhost:5000`.

## 📝 Using the Dashboard

1. **Select Model Type**: Choose LSTM, Autoencoder, or Isolation Forest from the sidebar
2. **Generate Data**: Use sliders to control number of patients (if generating new data)
3. **Select Patient**: Choose a patient from the dropdown
4. **View Results**: 
   - **Vitals Timeline**: See all vital signs over time
   - **Anomaly Scores**: View anomaly detection scores with threshold
   - **Explanations**: Read why alerts were triggered

## 🧪 Testing the API

### Health Check
```bash
curl http://localhost:5000/api/health
```

### Single Prediction
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d @test_request.json
```

Where `test_request.json` contains:
```json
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
    }
  ]
}
```

## ⚠️ Troubleshooting

### "Model not loaded" Error
- Make sure you've trained models using `train_models.py`
- Or provide a model path in the dashboard sidebar

### Import Errors
- Ensure you've installed all requirements: `pip install -r requirements.txt`
- Check that you're in the VITALGUARD directory

### Out of Memory
- Reduce batch size: `python train_models.py --batch-size 16`
- Reduce number of patients in data generation

## 📚 Next Steps

- Read the full [README.md](README.md) for detailed documentation
- Explore model evaluation results in `results/`
- Customize models in `models/` directory
- Add your own data by modifying `data_generation/synthetic_data.py`

