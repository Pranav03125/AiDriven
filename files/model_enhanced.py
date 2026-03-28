"""
model_enhanced.py — CardioSense AI Enhanced
NEW FEATURES:
  - Window-by-window risk breakdown (per 5-min segment)
  - Poincaré scatter plot data (SD1/SD2 visualization)
  - Frequency domain analysis (LF/HF power)
  - R-peak markers for ECG overlay
  - PDF report generation
  - Enhanced pipeline statistics
"""

import numpy as np
import pandas as pd
import joblib
import os
import warnings
from io import BytesIO

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass

try:
    import wfdb
    import neurokit2 as nk
    from scipy import signal as scipy_signal
    WFDB_AVAILABLE = True
except ImportError:
    WFDB_AVAILABLE = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

FEATURE_COLS = [
    "HRV_SDNN", "HRV_RMSSD", "HRV_pNN50",
    "HRV_SampEn", "HRV_ApEn",
    "HRV_DFA_alpha1", "HRV_DFA_alpha2",
    "HRV_SD1", "HRV_SD2", "HRV_SD1SD2",
]

WINDOW_LENGTH_SEC = 5 * 60
MIN_BEATS_PER_WINDOW = 50


def clean_for_json(obj):
    """Convert numpy types to Python native types for JSON serialization"""
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (np.float32, np.float64, np.float16)):
        v = float(obj)
        return 0.0 if (np.isnan(v) or np.isinf(v)) else v
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, list):
        return [clean_for_json(v) for v in obj]
    try:
        if pd.isna(obj):
            return 0.0
    except Exception:
        pass
    return obj


def compute_frequency_domain(rr_intervals, fs=4):
    """
    Compute frequency domain HRV features (LF, HF power)
    
    Args:
        rr_intervals: RR intervals in ms
        fs: Resampling frequency for frequency analysis (Hz)
    
    Returns:
        dict with LF_power, HF_power, LF_HF_ratio, total_power
    """
    try:
        # Remove outliers
        rr_clean = rr_intervals[
            (rr_intervals > np.percentile(rr_intervals, 5)) & 
            (rr_intervals < np.percentile(rr_intervals, 95))
        ]
        
        if len(rr_clean) < 10:
            return None
        
        # Interpolate to regular sampling
        time_rr = np.cumsum(rr_clean) / 1000.0  # Convert to seconds
        time_interp = np.arange(0, time_rr[-1], 1/fs)
        rr_interp = np.interp(time_interp, time_rr, rr_clean)
        
        # Detrend
        rr_detrend = scipy_signal.detrend(rr_interp)
        
        # Compute PSD using Welch's method
        freqs, psd = scipy_signal.welch(
            rr_detrend,
            fs=fs,
            nperseg=min(256, len(rr_detrend)),
            scaling='density'
        )
        
        # Define frequency bands
        vlf_band = (0.003, 0.04)  # Very low frequency
        lf_band = (0.04, 0.15)    # Low frequency
        hf_band = (0.15, 0.4)     # High frequency
        
        # Calculate power in each band
        vlf_power = np.trapz(psd[(freqs >= vlf_band[0]) & (freqs < vlf_band[1])], 
                            freqs[(freqs >= vlf_band[0]) & (freqs < vlf_band[1])])
        lf_power = np.trapz(psd[(freqs >= lf_band[0]) & (freqs < lf_band[1])], 
                           freqs[(freqs >= lf_band[0]) & (freqs < lf_band[1])])
        hf_power = np.trapz(psd[(freqs >= hf_band[0]) & (freqs < hf_band[1])], 
                           freqs[(freqs >= hf_band[0]) & (freqs < hf_band[1])])
        
        total_power = vlf_power + lf_power + hf_power
        lf_hf_ratio = lf_power / hf_power if hf_power > 0 else 0
        
        return {
            "VLF_power": float(vlf_power),
            "LF_power": float(lf_power),
            "HF_power": float(hf_power),
            "total_power": float(total_power),
            "LF_HF_ratio": float(lf_hf_ratio),
            "LF_nu": float(lf_power / (lf_power + hf_power) * 100) if (lf_power + hf_power) > 0 else 0,
            "HF_nu": float(hf_power / (lf_power + hf_power) * 100) if (lf_power + hf_power) > 0 else 0,
        }
    except Exception as e:
        print(f"Frequency domain analysis failed: {e}")
        return None


def extract_poincare_data(rr_intervals, max_points=500):
    """
    Extract Poincaré plot data (RR_n vs RR_n+1)
    
    Args:
        rr_intervals: RR intervals in ms
        max_points: Maximum number of points to return
    
    Returns:
        dict with x, y coordinates and SD1, SD2 values
    """
    if len(rr_intervals) < 2:
        return None
    
    rr_n = rr_intervals[:-1]
    rr_n1 = rr_intervals[1:]
    
    # Downsample if too many points
    if len(rr_n) > max_points:
        step = len(rr_n) // max_points
        rr_n = rr_n[::step][:max_points]
        rr_n1 = rr_n1[::step][:max_points]
    
    # Calculate SD1 and SD2
    sd1 = np.std(np.subtract(rr_n1, rr_n) / np.sqrt(2))
    sd2 = np.std(np.add(rr_n1, rr_n) / np.sqrt(2))
    
    return {
        "x": [float(v) for v in rr_n],
        "y": [float(v) for v in rr_n1],
        "SD1": float(sd1),
        "SD2": float(sd2),
        "SD1_SD2_ratio": float(sd1 / sd2) if sd2 > 0 else 0,
    }


def extract_features_enhanced(ecg_signal, fs=360):
    """
    Enhanced feature extraction with window-by-window analysis
    
    Returns:
        - features_dict: Average HRV features
        - ecg_cleaned_list: Cleaned ECG signal
        - pipeline_stats: Overall pipeline statistics
        - window_analysis: Per-window breakdown with risk scores
        - poincare_data: Poincaré plot data
        - frequency_data: Frequency domain analysis
        - rpeak_locations: R-peak sample indices for overlay
    """
    ecg_signal = np.array(ecg_signal).flatten()

    # Step 1 — Clean + R-peak detection
    ecg_cleaned = nk.ecg_clean(ecg_signal, sampling_rate=fs)
    ecg_signals, ecg_info = nk.ecg_process(ecg_cleaned, sampling_rate=fs)
    rpeaks = ecg_info["ECG_R_Peaks"]

    if len(rpeaks) < 10:
        raise ValueError(
            f"Only {len(rpeaks)} R-peaks detected — signal too short or too noisy."
        )

    total_duration_sec = len(ecg_signal) / fs
    rpeaks_time = rpeaks / fs

    # Calculate RR intervals
    rr_ms = np.diff(rpeaks) / fs * 1000
    inst_hr = 60000.0 / rr_ms

    # Poincaré data
    poincare_data = extract_poincare_data(rr_ms)
    
    # Frequency domain analysis
    frequency_data = compute_frequency_domain(rr_ms, fs=4)

    # R-peak locations (downsampled for overlay)
    rp_step = max(1, len(rpeaks) // 500)
    rpeak_locations = [int(v) for v in rpeaks[::rp_step][:500]]

    # RR interval samples
    rr_step = max(1, len(rr_ms) // 300)
    rr_samples = [round(float(v), 2) for v in rr_ms[::rr_step][:300]]

    # RR tachogram (beat-by-beat timeline)
    beat_times = np.cumsum(rr_ms) / 1000.0  # Convert to seconds
    tach_step = max(1, len(beat_times) // 500)
    rr_tachogram = {
        "time": [round(float(t), 2) for t in beat_times[::tach_step][:500]],
        "rr": [round(float(v), 2) for v in rr_ms[::tach_step][:500]],
    }

    # Pipeline stats
    pipeline_stats = {
        "total_duration_sec": round(total_duration_sec, 2),
        "sampling_rate_hz": int(fs),
        "total_samples": int(len(ecg_signal)),
        "r_peak_count": int(len(rpeaks)),
        "rr_count": int(len(rr_ms)),
        "rr_mean_ms": round(float(np.mean(rr_ms)), 2),
        "rr_min_ms": round(float(np.min(rr_ms)), 2),
        "rr_max_ms": round(float(np.max(rr_ms)), 2),
        "rr_std_ms": round(float(np.std(rr_ms)), 2),
        "mean_bpm": round(float(np.mean(inst_hr)), 1),
        "min_bpm": round(float(np.min(inst_hr)), 1),
        "max_bpm": round(float(np.max(inst_hr)), 1),
        "windows_processed": 0,
        "rr_samples": rr_samples,
        "rpeak_indices": rpeak_locations,
        "rr_tachogram": rr_tachogram,
    }

    # Step 2 — Window-by-window analysis
    window_rows = []
    window_analysis = []
    start_time = 0.0
    window_idx = 0

    while start_time + WINDOW_LENGTH_SEC <= total_duration_sec:
        end_time = start_time + WINDOW_LENGTH_SEC
        mask = (rpeaks_time >= start_time) & (rpeaks_time < end_time)
        rp_win = rpeaks[mask]

        if len(rp_win) > MIN_BEATS_PER_WINDOW:
            peaks_dict = {"ECG_R_Peaks": rp_win}
            try:
                hrv_t = nk.hrv_time(peaks_dict, sampling_rate=fs, show=False)
                hrv_nl = nk.hrv_nonlinear(peaks_dict, sampling_rate=fs, show=False)
                hrv_all = pd.concat([hrv_t, hrv_nl], axis=1)
                
                if not [c for c in FEATURE_COLS if c not in hrv_all.columns]:
                    window_features = hrv_all[FEATURE_COLS].iloc[0].to_dict()
                    window_rows.append(window_features)
                    
                    # Store window info
                    window_analysis.append({
                        "window_index": window_idx,
                        "start_time": round(start_time, 1),
                        "end_time": round(end_time, 1),
                        "beat_count": int(len(rp_win)),
                        "features": clean_for_json(window_features),
                    })
            except Exception:
                pass

        start_time += WINDOW_LENGTH_SEC
        window_idx += 1

    # Step 3 — Fallback for short signals
    if not window_rows:
        peaks_dict = {"ECG_R_Peaks": rpeaks}
        hrv_t = nk.hrv_time(peaks_dict, sampling_rate=fs, show=False)
        hrv_nl = nk.hrv_nonlinear(peaks_dict, sampling_rate=fs, show=False)
        hrv_all = pd.concat([hrv_t, hrv_nl], axis=1)
        missing = [c for c in FEATURE_COLS if c not in hrv_all.columns]
        if missing:
            raise ValueError(f"NeuroKit2 did not produce columns: {missing}")
        
        window_features = hrv_all[FEATURE_COLS].iloc[0].to_dict()
        window_rows.append(window_features)
        
        window_analysis.append({
            "window_index": 0,
            "start_time": 0.0,
            "end_time": round(total_duration_sec, 1),
            "beat_count": int(len(rpeaks)),
            "features": clean_for_json(window_features),
        })

    pipeline_stats["windows_processed"] = len(window_rows)

    # Step 4 — Average across windows
    windows_df = pd.DataFrame(window_rows)[FEATURE_COLS]
    mean_row = windows_df.mean().to_dict()
    features = clean_for_json(mean_row)

    return (
        features,
        ecg_cleaned.tolist(),
        pipeline_stats,
        window_analysis,
        poincare_data,
        frequency_data,
        rpeak_locations,
    )


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "model.pkl not found.\n"
            "Run: import joblib; joblib.dump(rf, 'model.pkl') in Colab\n"
            "Then place model.pkl in the project folder."
        )
    return joblib.load(MODEL_PATH)


def predict_ecg_enhanced(file_storage):
    """
    Enhanced prediction with all new features
    
    Returns comprehensive dict with:
        - Basic prediction info
        - Window-by-window analysis
        - Poincaré data
        - Frequency domain data
        - R-peak locations
        - Enhanced pipeline stats
    """
    if not WFDB_AVAILABLE:
        raise ImportError("Run: pip install wfdb neurokit2 scipy")

    filename = file_storage.filename
    temp_dir = os.path.join(BASE_DIR, "temp")
    os.makedirs(temp_dir, exist_ok=True)
    tmp_path = os.path.join(temp_dir, filename)
    file_storage.save(tmp_path)

    try:
        # Load ECG data
        if filename.lower().endswith(".csv"):
            df = pd.read_csv(tmp_path)
            ecg = df["ecg"].values.astype(float) if "ecg" in df.columns \
                else df.iloc[:, 0].values.astype(float)
            fs = 360
        elif filename.lower().endswith(".dat"):
            record = wfdb.rdrecord(tmp_path[:-4])
            ecg, fs = record.p_signal[:, 0], record.fs
        elif filename.lower().endswith(".hea"):
            record = wfdb.rdrecord(tmp_path[:-4])
            ecg, fs = record.p_signal[:, 0], record.fs
        else:
            raise ValueError(
                f"Unsupported file '{filename}'. Use .csv, .dat or .hea."
            )

        # Enhanced feature extraction
        (
            features,
            ecg_cleaned,
            pipeline_stats,
            window_analysis,
            poincare_data,
            frequency_data,
            rpeak_locations,
        ) = extract_features_enhanced(ecg, fs)

        # Model prediction
        model = load_model()
        X = pd.DataFrame([features])[FEATURE_COLS]
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

        proba = model.predict_proba(X)[0]
        pred = int(model.predict(X)[0])
        normal_prob = float(proba[0])
        anomaly_prob = float(proba[1])

        label = "Anomaly Detected" if pred == 1 else "Normal Rhythm"
        risk = round(anomaly_prob, 4)

        # Risk tier
        if risk < 0.30:
            risk_tier = "Low Risk"
            risk_color = "green"
        elif risk < 0.60:
            risk_tier = "Moderate Risk"
            risk_color = "orange"
        else:
            risk_tier = "High Risk"
            risk_color = "red"

        # Window-level predictions
        for window in window_analysis:
            X_win = pd.DataFrame([window["features"]])[FEATURE_COLS]
            X_win = X_win.replace([np.inf, -np.inf], np.nan).fillna(0)
            proba_win = model.predict_proba(X_win)[0]
            window["risk_score"] = round(float(proba_win[1]), 4)
            window["prediction"] = "Anomaly" if proba_win[1] >= 0.5 else "Normal"

        # Downsample ECG for display
        step = max(1, len(ecg_cleaned) // 500)
        ecg_samples = [float(v) for v in ecg_cleaned[::step][:500]]

        return {
            "prediction": label,
            "risk_score": risk,
            "risk_tier": risk_tier,
            "risk_color": risk_color,
            "features": features,
            "ecg_data": ecg_samples,
            "normal_prob": normal_prob,
            "anomaly_prob": anomaly_prob,
            "pipeline_stats": pipeline_stats,
            "window_analysis": window_analysis,
            "poincare_data": poincare_data,
            "frequency_data": frequency_data,
            "rpeak_locations": rpeak_locations,
        }

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    print("Enhanced model with window-by-window analysis, Poincaré, and frequency domain features")
    print("To train a new model, uncomment and run the train_and_save_model() function from the original model.py")