import warnings
import os
import traceback
from flask import Flask, render_template, request, jsonify
from model import predict_ecg

# ─────────────────────────────────────────────
# SILENCE WARNINGS (Prevents JSON Corruption)
# ─────────────────────────────────────────────
# Ignore version mismatch and runtime division warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50MB limit


# ─────────────────────────────────────────────
# HOME ROUTE
# ─────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")


# ─────────────────────────────────────────────
# PREDICTION ROUTE
# ─────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():

    # Check file exists
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]

    # Check filename
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        print(f"Received file: {file.filename}")

        # Call model logic
        label, risk, features, ecg_samples, normal_prob, anomaly_prob = predict_ecg(file)

        # Risk classification
        if risk < 0.30:
            risk_tier = "Low Risk"
            risk_color = "green"
        elif risk < 0.60:
            risk_tier = "Moderate Risk"
            risk_color = "orange"
        else:
            risk_tier = "High Risk"
            risk_color = "red"

        # Response (Ensure all numeric values are standard Python floats)
        return jsonify({
            "prediction": str(label),
            "risk_score": float(risk),
            "risk_tier": risk_tier,
            "risk_color": risk_color,
            "features": features,
            "ecg_data": ecg_samples,
            "normal_prob": float(normal_prob),
            "anomaly_prob": float(anomaly_prob)
        })

    except FileNotFoundError:
        return jsonify({"error": "model.pkl not found in project folder"}), 500

    except Exception as e:
        # We explicitly catch the exception to return it as JSON
        return jsonify({
            "error": "Internal Server Error",
            "message": str(e),
            "details": traceback.format_exc()
        }), 500


# ─────────────────────────────────────────────
# RUN APP
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)