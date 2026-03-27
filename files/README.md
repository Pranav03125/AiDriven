# CardioSense AI — Setup Guide

## Project Structure
```
project/
├── app.py               ← Flask backend
├── model.py             ← ML pipeline (feature extraction + predict)
├── model.pkl            ← Trained XGBoost model (generated after Step 2)
├── templates/
│     └── index.html     ← Frontend UI
└── static/
      ├── style.css
      └── script.js
```

## Step 1 — Install dependencies
```bash
pip install flask wfdb neurokit2 pyhrv xgboost scikit-learn numpy pandas joblib
```

## Step 2 — Train and save the model (run ONCE)
```bash
python model.py
```
This downloads MIT-BIH records, trains XGBoost, and saves `model.pkl`.

> ⚠️ If you already have a trained model from your notebook, save it manually:
> ```python
> import joblib
> joblib.dump(your_clf, "model.pkl")   # run this in your notebook
> ```

## Step 3 — Run the website
```bash
python app.py
```
Open → http://127.0.0.1:5000

## Uploading ECG Files
- **CSV**: first column = ECG signal values (360 Hz assumed)
- **WFDB**: upload the `.dat` file (`.hea` must be in same folder)

## What the Website Shows
- ✅ ECG signal chart
- ✅ Prediction: Normal / Anomaly Detected
- ✅ Risk Score (0–100%) with color gauge
- ✅ Risk Tier: Low / Moderate / High
- ✅ All 10 HRV features with descriptions

## Say in Review
> "We developed a web-based interface using Flask that processes uploaded ECG signals
> through our nonlinear HRV feature extraction pipeline — extracting SDNN, RMSSD,
> Sample Entropy, DFA, and Poincaré features — and returns real-time anomaly predictions
> with probabilistic risk scores using a trained XGBoost classifier."
