"""
model.py — CardioSense AI
Mirrors the EXACT pipeline from MinorProject.ipynb:
  - RandomForestClassifier (n_estimators=300)
  - Labels from annotation symbols (abnormal_threshold=0.1)
  - HRV features via nk.hrv_time() + nk.hrv_nonlinear()
  - Records: 100, 101, 106, 109, 119, 209
"""

import numpy as np
import pandas as pd
import joblib
import os
import warnings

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
    WFDB_AVAILABLE = True
except ImportError:
    WFDB_AVAILABLE = False

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# ── The exact 10 feature columns used in training ────────────────────────────
FEATURE_COLS = [
    "HRV_SDNN",
    "HRV_RMSSD",
    "HRV_pNN50",
    "HRV_SampEn",
    "HRV_ApEn",
    "HRV_DFA_alpha1",
    "HRV_DFA_alpha2",
    "HRV_SD1",
    "HRV_SD2",
    "HRV_SD1SD2",
]

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: clean numpy types for JSON
# ─────────────────────────────────────────────────────────────────────────────
def clean_for_json(obj):
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, (np.float32, np.float64, np.float16)):
        v = float(obj)
        return 0.0 if (np.isnan(v) or np.isinf(v)) else v
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    try:
        if pd.isna(obj):
            return 0.0
    except Exception:
        pass
    return obj


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE EXTRACTION — mirrors notebook's windowed pipeline (Cell 10 + Cell 24)
# Training used 5-minute windows; inference must do the same.
# ─────────────────────────────────────────────────────────────────────────────

WINDOW_LENGTH_SEC    = 5 * 60   # 5 minutes — same as notebook
MIN_BEATS_PER_WINDOW = 50       # same as notebook


def extract_features_from_signal(ecg_signal, fs=360):
    """
    Splits the ECG signal into 5-minute windows (matching training),
    extracts HRV features from each valid window, then returns the
    mean feature vector across all windows — exactly as the notebook's
    analyze_record() function does.

    Returns: (features_dict, ecg_cleaned_list)
    """
    ecg_signal = np.array(ecg_signal).flatten()

    # --- Step 1: clean + detect R-peaks ---
    ecg_cleaned = nk.ecg_clean(ecg_signal, sampling_rate=fs)
    ecg_signals, ecg_info = nk.ecg_process(ecg_cleaned, sampling_rate=fs)
    rpeaks = ecg_info["ECG_R_Peaks"]

    if len(rpeaks) < 10:
        raise ValueError(
            f"Only {len(rpeaks)} R-peaks detected — signal too short or too noisy."
        )

    total_duration_sec = len(ecg_signal) / fs
    rpeaks_time        = rpeaks / fs

    # --- Step 2: Slide 5-minute windows (same as notebook Cell 10) ---
    window_rows = []
    start_time  = 0.0

    while start_time + WINDOW_LENGTH_SEC <= total_duration_sec:
        end_time = start_time + WINDOW_LENGTH_SEC
        mask     = (rpeaks_time >= start_time) & (rpeaks_time < end_time)
        rp_win   = rpeaks[mask]

        if len(rp_win) > MIN_BEATS_PER_WINDOW:
            peaks_dict = {"ECG_R_Peaks": rp_win}
            try:
                hrv_time      = nk.hrv_time(peaks_dict,     sampling_rate=fs, show=False)
                hrv_nonlinear = nk.hrv_nonlinear(peaks_dict, sampling_rate=fs, show=False)
                hrv_all       = pd.concat([hrv_time, hrv_nonlinear], axis=1)

                missing = [c for c in FEATURE_COLS if c not in hrv_all.columns]
                if not missing:
                    window_rows.append(hrv_all[FEATURE_COLS].iloc[0].to_dict())
            except Exception:
                pass  # skip noisy window

        start_time += WINDOW_LENGTH_SEC

    # --- Step 3: Fall back to single whole-signal window if too short ---
    # (handles short uploads < 5 min)
    if not window_rows:
        peaks_dict    = {"ECG_R_Peaks": rpeaks}
        hrv_time      = nk.hrv_time(peaks_dict,     sampling_rate=fs, show=False)
        hrv_nonlinear = nk.hrv_nonlinear(peaks_dict, sampling_rate=fs, show=False)
        hrv_all       = pd.concat([hrv_time, hrv_nonlinear], axis=1)

        missing = [c for c in FEATURE_COLS if c not in hrv_all.columns]
        if missing:
            raise ValueError(f"NeuroKit2 did not produce columns: {missing}")
        window_rows.append(hrv_all[FEATURE_COLS].iloc[0].to_dict())

    # --- Step 4: Average across windows (same as notebook analyze_record) ---
    windows_df = pd.DataFrame(window_rows)[FEATURE_COLS]
    mean_row   = windows_df.mean().to_dict()

    features = clean_for_json(mean_row)
    return features, ecg_cleaned.tolist()


# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "model.pkl not found.\n"
            "Save your trained model from the Colab notebook:\n"
            "    import joblib; joblib.dump(rf, 'model.pkl')\n"
            "Then place model.pkl in the project/ folder."
        )
    return joblib.load(MODEL_PATH)


# ─────────────────────────────────────────────────────────────────────────────
# PREDICT — called by Flask
# ─────────────────────────────────────────────────────────────────────────────
def predict_ecg(file_storage):
    """
    Accepts a Flask FileStorage (.csv or .dat).
    Returns: (label, risk_score, features_dict, ecg_samples, normal_prob, anomaly_prob)

    Label mapping (matches notebook):
        0 → Normal Rhythm
        1 → Anomaly Detected
    risk_score = P(class=1) = anomaly probability
    """
    if not WFDB_AVAILABLE:
        raise ImportError(
            "Required libraries missing. Run:\n"
            "  pip install wfdb neurokit2"
        )

    filename = file_storage.filename
    temp_dir = os.path.join(BASE_DIR, "temp")
    os.makedirs(temp_dir, exist_ok=True)
    tmp_path = os.path.join(temp_dir, filename)
    file_storage.save(tmp_path)

    try:
        # ── Load ECG signal ──────────────────────────────────────────────────
        if filename.lower().endswith(".csv"):
            df  = pd.read_csv(tmp_path)
            # Accept a column named 'ecg' (as in notebook Cell 19),
            # otherwise fall back to first column
            if "ecg" in df.columns:
                ecg = df["ecg"].values.astype(float)
            else:
                ecg = df.iloc[:, 0].values.astype(float)
            fs = 360   # default; user can override if they add a 'fs' header

        elif filename.lower().endswith(".dat"):
            record_name = tmp_path[:-4]   # strip ".dat"
            record = wfdb.rdrecord(record_name)
            ecg = record.p_signal[:, 0]
            fs  = record.fs

        elif filename.lower().endswith(".hea"):
            record_name = tmp_path[:-4]   # strip ".hea"
            record = wfdb.rdrecord(record_name)
            ecg = record.p_signal[:, 0]
            fs  = record.fs

        else:
            raise ValueError(
                f"Unsupported file type '{filename}'. "
                "Please upload a .csv or WFDB .dat / .hea file."
            )

        # ── Feature extraction (exact notebook pipeline) ─────────────────────
        features, ecg_cleaned = extract_features_from_signal(ecg, fs)

        # ── Inference ────────────────────────────────────────────────────────
        model = load_model()

        X = pd.DataFrame([features])[FEATURE_COLS]          # enforce column order
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)  # safety

        # predict_proba returns [P(class=0), P(class=1)]
        # class 0 = Normal, class 1 = Anomaly  (notebook label convention)
        proba        = model.predict_proba(X)[0]
        pred         = int(model.predict(X)[0])
        normal_prob  = float(proba[0])
        anomaly_prob = float(proba[1])

        label = "Anomaly Detected" if pred == 1 else "Normal Rhythm"
        risk  = round(anomaly_prob, 4)   # displayed as risk score in the UI

        # ── Downsample ECG for chart (max 500 pts) ───────────────────────────
        step = max(1, len(ecg_cleaned) // 500)
        ecg_samples = [float(v) for v in ecg_cleaned[::step][:500]]

        return label, risk, features, ecg_samples, normal_prob, anomaly_prob

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ─────────────────────────────────────────────────────────────────────────────
# RETRAIN HELPER — mirrors notebook exactly
# Run once:  python model.py
# ─────────────────────────────────────────────────────────────────────────────
def train_and_save_model():
    """
    Replicates Cells 10-12 + Cell 20 of the notebook.
    Uses annotation-based labeling (abnormal_threshold=0.1).
    Trains RandomForestClassifier(n_estimators=300) — same as notebook.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report

    # Same records as notebook Cell 11
    RECORDS = ["100", "101", "106", "109", "119", "209"]
    WINDOW_LENGTH_SEC     = 5 * 60   # 5-minute windows
    MIN_BEATS_PER_WINDOW  = 50
    ABNORMAL_THRESHOLD    = 0.1      # >10% non-N beats → anomaly
    NORMAL_SYMBOL         = "N"

    all_rows = []

    for record_id in RECORDS:
        print(f"Processing record {record_id} ...")
        try:
            record     = wfdb.rdrecord(record_id, pn_dir="mitdb")
            annotation = wfdb.rdann(record_id, "atr", pn_dir="mitdb")
        except Exception as e:
            print(f"  ✗ Could not load: {e}")
            continue

        fs     = record.fs
        signal = record.p_signal[:, 0]

        ecg_cleaned         = nk.ecg_clean(signal, sampling_rate=fs)
        _, ecg_info         = nk.ecg_process(ecg_cleaned, sampling_rate=fs)
        rpeaks              = ecg_info["ECG_R_Peaks"]
        rpeaks_time         = rpeaks / fs
        total_duration_sec  = len(signal) / fs

        ann_times   = annotation.sample / fs
        ann_symbols = np.array(annotation.symbol)

        def label_window(start_t, end_t):
            mask    = (ann_times >= start_t) & (ann_times < end_t)
            symbols = ann_symbols[mask]
            if len(symbols) == 0:
                return np.nan
            frac_abnormal = np.sum(symbols != NORMAL_SYMBOL) / len(symbols)
            return 1 if frac_abnormal >= ABNORMAL_THRESHOLD else 0

        start_time    = 0.0
        window_index  = 0
        record_rows   = 0

        while start_time + WINDOW_LENGTH_SEC <= total_duration_sec:
            end_time = start_time + WINDOW_LENGTH_SEC
            mask     = (rpeaks_time >= start_time) & (rpeaks_time < end_time)
            rp_win   = rpeaks[mask]

            if len(rp_win) > MIN_BEATS_PER_WINDOW:
                peaks_dict = {"ECG_R_Peaks": rp_win}
                try:
                    hrv_t  = nk.hrv_time(peaks_dict,     sampling_rate=fs, show=False)
                    hrv_nl = nk.hrv_nonlinear(peaks_dict, sampling_rate=fs, show=False)
                    hrv    = pd.concat([hrv_t, hrv_nl], axis=1)

                    cols = [c for c in FEATURE_COLS if c in hrv.columns]
                    if len(cols) < len(FEATURE_COLS):
                        print(f"  Window {window_index}: missing cols {set(FEATURE_COLS)-set(cols)}, skipping")
                    else:
                        row = hrv[FEATURE_COLS].iloc[0].to_dict()
                        row["label"]          = label_window(start_time, end_time)
                        row["record_id"]      = record_id
                        row["window_index"]   = window_index
                        row["start_time_sec"] = start_time
                        row["end_time_sec"]   = end_time
                        all_rows.append(row)
                        record_rows += 1
                except Exception as e:
                    print(f"  Window {window_index} failed: {e}")

            start_time   += WINDOW_LENGTH_SEC
            window_index += 1

        print(f"  ✓ {record_rows} windows extracted")

    # Build dataframe
    all_df = pd.DataFrame(all_rows)
    all_df = all_df.dropna(subset=["label"])
    all_df["label"] = all_df["label"].astype(int)

    print("\nLabel distribution:")
    print(all_df["label"].value_counts())

    X = all_df[FEATURE_COLS].values
    y = all_df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    # Same as notebook Cell 20
    rf = RandomForestClassifier(n_estimators=300, random_state=42)
    rf.fit(X_train, y_train)

    print("\nClassification Report:")
    print(classification_report(y_test, rf.predict(X_test)))

    joblib.dump(rf, MODEL_PATH)
    print(f"\nModel saved → {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save_model()