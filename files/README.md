# CardioSense AI — Enhanced Edition

> **Silent Cardiac Anomaly Detection** with Advanced Visualizations and Interactive Analysis

![Version](https://img.shields.io/badge/version-2.0-blue)
![Python](https://img.shields.io/badge/python-3.8+-green)
![License](https://img.shields.io/badge/license-Academic-orange)

## 🚀 What's New in Enhanced Edition

### Advanced Visualizations
- **Window-by-Window Risk Breakdown** — Analyze 5-minute segments individually with per-window risk scores
- **Poincaré Scatter Plot** — SD1/SD2 visualization for autonomic nervous system analysis
- **Frequency Domain Analysis** — LF/HF power spectrum with bar chart visualization
- **RR Interval Tachogram** — Beat-by-beat timeline showing heart rhythm variability
- **HRV Feature Radar Chart** — Visual comparison of all 10 HRV features
- **R-Peak Markers** — Overlay R-peak locations on ECG signal

### Interactive Features
- **Live ECG Playback Animation** — Watch ECG signal render in real-time
- **Zoom & Pan on ECG** — Inspect signal details with interactive controls
- **Window Navigation** — Browse through individual 5-minute analysis windows
- **Risk History Tracking** — Compare multiple uploads over time
- **Exportable PDF Reports** — Generate professional reports for clinical review

### Clinical Enhancements
- **Per-Window Prediction** — Individual risk scores for each time segment
- **Frequency Domain Metrics** — VLF, LF, HF power and LF/HF ratio
- **Enhanced Pipeline Stats** — Detailed signal processing metrics
- **Multi-Upload Comparison** — Track risk trends across analyses

---

## 📁 Project Structure

```
CardioSense-AI-Enhanced/
├── app_enhanced.py           # Flask backend with new endpoints
├── model_enhanced.py         # Enhanced ML pipeline
├── model.pkl                 # Trained Random Forest model
├── templates/
│   └── index_enhanced.html   # Enhanced frontend UI
├── static/
│   ├── style_enhanced.css    # Enhanced styling
│   └── script_enhanced.js    # Interactive visualizations
├── temp/                     # Temporary file storage
├── risk_history.json         # Analysis history database
└── README_ENHANCED.md        # This file
```

---

## 🔧 Installation

### Step 1: Install Dependencies

```bash
pip install flask wfdb neurokit2 scipy scikit-learn numpy pandas joblib reportlab
```

**Required Packages:**
- `flask` — Web framework
- `wfdb` — ECG file reading (MIT-BIH format)
- `neurokit2` — HRV feature extraction
- `scipy` — Frequency domain analysis
- `scikit-learn` — Random Forest classifier
- `numpy`, `pandas` — Data processing
- `joblib` — Model persistence
- `reportlab` — PDF report generation

### Step 2: Verify Model File

Ensure `model.pkl` is in the project root. If you trained your own model:

```python
import joblib
joblib.dump(your_trained_model, "model.pkl")
```

### Step 3: Run the Application

```bash
python app_enhanced.py
```

Open your browser to: **http://127.0.0.1:5000**

---

## 📊 Features Overview

### 1. Window-by-Window Analysis
- **5-minute segments** — Each window analyzed independently
- **Per-window risk scores** — Identify high-risk time periods
- **Interactive navigation** — Browse through windows with ←/→ buttons
- **Beat count tracking** — Monitor signal quality per window

### 2. Poincaré Plot
- **SD1** (short-term variability) — Parasympathetic activity
- **SD2** (long-term variability) — Sympathetic/parasympathetic balance
- **SD1/SD2 ratio** — Autonomic nervous system index
- **Scatter visualization** — RR(n) vs RR(n+1) phase space

### 3. Frequency Domain
- **VLF Power** (0.003-0.04 Hz) — Very low frequency
- **LF Power** (0.04-0.15 Hz) — Sympathetic + parasympathetic
- **HF Power** (0.15-0.4 Hz) — Parasympathetic
- **LF/HF Ratio** — Sympathovagal balance indicator

### 4. RR Interval Tachogram
- **Beat-by-beat timeline** — Temporal RR interval variations
- **Time-series visualization** — Identify rhythm patterns
- **Arrhythmia detection** — Spot irregular intervals

### 5. Interactive ECG
- **Live playback** — Animated ECG rendering
- **Zoom & pan** — Detailed signal inspection
- **R-peak markers** — Visual heartbeat indicators
- **Reset controls** — Quick view restoration

### 6. HRV Radar Chart
- **10 feature visualization** — All HRV metrics on one chart
- **Normalized scaling** — Easy comparison across features
- **Feature balance** — Identify dominant components

### 7. Risk History
- **Multi-upload tracking** — Compare analyses over time
- **Trend visualization** — Line chart of risk scores
- **File identification** — Each upload labeled with filename
- **History management** — Clear history option

### 8. PDF Export
- **Professional reports** — Clinical-grade documentation
- **Summary statistics** — All key metrics included
- **Feature tables** — Detailed HRV values
- **Timestamp tracking** — Analysis date/time

---

## 🎯 Use Cases

### For Researchers
- **Temporal analysis** — Study how risk varies over time within a single recording
- **Feature correlation** — Compare Poincaré, frequency, and time-domain metrics
- **Dataset evaluation** — Batch analyze multiple ECG files and compare trends

### For Clinicians
- **Risk stratification** — Identify high-risk time periods within long recordings
- **Autonomic assessment** — Evaluate sympathovagal balance via LF/HF ratio
- **Report generation** — Export PDF for medical records

### For Students
- **Learning HRV analysis** — Visualize how different HRV features relate
- **Signal processing** — Understand R-peak detection and RR interval extraction
- **ML in healthcare** — See Random Forest classification in action

---

## 📖 How It Works

### Pipeline Architecture

```
ECG Signal (CSV/WFDB)
    ↓
[1] Signal Cleaning (NeuroKit2)
    ↓
[2] R-Peak Detection (Pan-Tompkins)
    ↓
[3] RR Interval Extraction
    ↓
[4] 5-Minute Windowing
    ↓
[5] HRV Feature Extraction
    ├── Time Domain: SDNN, RMSSD, pNN50
    ├── Nonlinear: SampEn, ApEn, DFA α₁/α₂
    ├── Poincaré: SD1, SD2, SD1/SD2
    └── Frequency: VLF, LF, HF, LF/HF
    ↓
[6] Random Forest Classification
    ↓
Risk Score (0-100%) + Prediction
```

### Feature Extraction Details

**Time Domain:**
- **SDNN** — Standard deviation of all RR intervals
- **RMSSD** — Root mean square of successive differences
- **pNN50** — Percentage of successive RR intervals differing by >50ms

**Nonlinear:**
- **SampEn** — Sample Entropy (signal complexity)
- **ApEn** — Approximate Entropy (regularity)
- **DFA α₁** — Detrended Fluctuation Analysis (short-range scaling)
- **DFA α₂** — Long-range scaling exponent

**Poincaré:**
- **SD1** — Width of ellipse (short-term variability)
- **SD2** — Length of ellipse (long-term variability)
- **SD1/SD2** — Ratio indicating autonomic balance

**Frequency Domain:**
- **LF Power** — Sympathetic + parasympathetic activity
- **HF Power** — Parasympathetic (vagal) activity
- **LF/HF Ratio** — Sympathovagal balance

---

## 🔬 Technical Details

### Model Training
- **Algorithm:** Random Forest (300 trees)
- **Dataset:** MIT-BIH Arrhythmia Database
- **Records:** 100, 101, 106, 109, 119, 209
- **Labeling:** Annotation-based (abnormal_threshold=0.1)
- **Train/Test Split:** 70/30 with stratification

### Window Analysis
- **Window Size:** 5 minutes (300 seconds)
- **Minimum Beats:** 50 per window
- **Stride:** Non-overlapping windows
- **Fallback:** Full signal if <5 minutes

### Frequency Analysis
- **Method:** Welch's periodogram
- **Resampling:** 4 Hz interpolation
- **Detrending:** Linear detrend before PSD
- **Window:** Hamming (nperseg=256)

---

## 📄 API Endpoints

### `POST /predict`
Upload ECG file and get comprehensive analysis.

**Request:**
```http
POST /predict
Content-Type: multipart/form-data

file: [ECG file .csv/.dat/.hea]
```

**Response:**
```json
{
  "prediction": "Normal Rhythm",
  "risk_score": 0.15,
  "risk_tier": "Low Risk",
  "risk_color": "green",
  "features": { "HRV_SDNN": 42.5, ... },
  "window_analysis": [
    {
      "window_index": 0,
      "start_time": 0.0,
      "end_time": 300.0,
      "beat_count": 320,
      "risk_score": 0.12,
      "prediction": "Normal"
    }
  ],
  "poincare_data": {
    "x": [800, 820, ...],
    "y": [820, 815, ...],
    "SD1": 25.3,
    "SD2": 65.8
  },
  "frequency_data": {
    "LF_power": 1200.5,
    "HF_power": 850.3,
    "LF_HF_ratio": 1.41
  },
  "pipeline_stats": { ... },
  "ecg_data": [0.5, 0.6, ...],
  "rpeak_locations": [180, 360, ...]
}
```

### `GET /history`
Retrieve analysis history.

**Response:**
```json
{
  "history": [
    {
      "timestamp": "2024-03-27T10:30:00",
      "filename": "patient_001.csv",
      "prediction": "Normal Rhythm",
      "risk_score": 0.15,
      "risk_tier": "Low Risk"
    }
  ]
}
```

### `DELETE /history`
Clear all analysis history.

### `POST /export-pdf`
Generate PDF report for current analysis.

**Request:**
```json
POST /export-pdf
Content-Type: application/json

{
  "prediction": "...",
  "risk_score": 0.15,
  "features": { ... },
  ...
}
```

**Response:** PDF file download

---

## 🎨 UI Features

### Dark/Light Theme
- Toggle button in header
- Automatically saves preference
- All charts adapt to theme

### Responsive Design
- Desktop: Full feature set
- Mobile: Optimized layouts
- Touch-friendly controls

### Chart Interactions
- **Hover tooltips** — Detailed values on hover
- **Click navigation** — Click window bars to view details
- **Zoom/pan** — Mouse wheel and drag on ECG
- **Animations** — Smooth transitions and loading states

---

## 🧪 Testing with Sample Data

Use the included `100.dat` file (MIT-BIH record):

1. Start the application
2. Upload `100.dat`
3. Observe:
   - Overall risk: Low (normal sinus rhythm)
   - Multiple 5-minute windows analyzed
   - Poincaré plot shows tight clustering
   - Frequency domain shows balanced LF/HF

---

## ⚠️ Disclaimer

**For Academic/Research Use Only**

This application is a **proof-of-concept** for educational purposes and is **NOT** a certified medical device. Do not use for clinical diagnosis or treatment decisions.

Key Limitations:
- Not FDA approved
- Not clinically validated
- Requires expert medical interpretation
- Should not replace professional medical advice

---

## 📚 References

1. Goldberger, A., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215-e220.
2. Makowski, D., et al. (2021). NeuroKit2: A Python toolbox for neurophysiological signal processing. *Behavior Research Methods*.
3. Task Force of ESC/NASPE (1996). Heart rate variability: standards of measurement. *European Heart Journal*, 17(3), 354-381.

---

## 🤝 Contributing

This is an academic project. For improvements:
1. Fork the repository
2. Create feature branch
3. Submit pull request with detailed description

---

## 📧 Support

For questions about this implementation:
- Review the code comments
- Check the NeuroKit2 documentation
- Refer to HRV analysis literature

---

## 📝 License

**Academic Use License**

This project is for educational and research purposes. Not for commercial use without permission.

---

## 🎓 Academic Use Statement

> "We developed an enhanced web-based cardiac anomaly detection system using Flask that processes uploaded ECG signals through a comprehensive nonlinear HRV analysis pipeline. The system extracts 10 time-domain and nonlinear HRV features (SDNN, RMSSD, pNN50, SampEn, ApEn, DFA α₁/α₂, SD1, SD2, SD1/SD2) along with frequency-domain metrics (VLF, LF, HF power). A Random Forest classifier trained on MIT-BIH data provides window-by-window risk stratification with interactive visualizations including Poincaré plots, frequency spectrum analysis, RR tachograms, and feature radar charts. The system features ECG playback animation, zoom/pan capabilities, multi-upload risk history tracking, and exportable PDF reports for clinical documentation."

---

**Built with ❤️ for advancing cardiac care through AI**