"""
Fetal Health Decision Tree - Flask Web App
===========================================
Two pages:
  /            -> Prediction form (enter CTG features, get live prediction)
  /dashboard   -> Analysis dashboard (EDA + model evaluation graphs, interpretation)
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "decision_tree_model.joblib")
META_PATH = os.path.join(BASE_DIR, "model", "metadata.json")

model = joblib.load(MODEL_PATH)
with open(META_PATH) as f:
    metadata = json.load(f)

FEATURES = metadata["features"]
CLASS_NAMES = {int(k): v for k, v in metadata["class_names"].items()}
FEATURE_RANGES = metadata["feature_ranges"]

# Friendly display labels + short helper text for each feature on the form
FEATURE_INFO = {
    "baseline value": ("Baseline Fetal Heart Rate (bpm)", "Typical: 110–160 bpm"),
    "accelerations": ("Accelerations (per second)", "Rate of FHR accelerations"),
    "fetal_movement": ("Fetal Movement (per second)", "Rate of fetal movements"),
    "uterine_contractions": ("Uterine Contractions (per second)", "Rate of contractions"),
    "light_decelerations": ("Light Decelerations (per second)", "Mild FHR drops"),
    "severe_decelerations": ("Severe Decelerations (per second)", "Severe FHR drops"),
    "prolongued_decelerations": ("Prolonged Decelerations (per second)", "Long FHR drops"),
    "abnormal_short_term_variability": ("Abnormal Short-Term Variability (%)", "% time abnormal"),
    "mean_value_of_short_term_variability": ("Mean Short-Term Variability", "Beat-to-beat variation"),
    "percentage_of_time_with_abnormal_long_term_variability": ("Abnormal Long-Term Variability (%)", "% time abnormal"),
    "mean_value_of_long_term_variability": ("Mean Long-Term Variability", "Longer-trend variation"),
    "histogram_width": ("Histogram Width", "FHR histogram width"),
    "histogram_min": ("Histogram Minimum", "Lowest FHR value"),
    "histogram_max": ("Histogram Maximum", "Highest FHR value"),
    "histogram_number_of_peaks": ("Histogram Peaks", "Number of histogram peaks"),
    "histogram_number_of_zeroes": ("Histogram Zeroes", "Number of histogram zero bins"),
    "histogram_mode": ("Histogram Mode", "Most frequent FHR value"),
    "histogram_mean": ("Histogram Mean", "Average FHR value"),
    "histogram_median": ("Histogram Median", "Median FHR value"),
    "histogram_variance": ("Histogram Variance", "Spread of FHR values"),
    "histogram_tendency": ("Histogram Tendency", "-1 = left, 0 = symmetric, 1 = right"),
}

CLASS_STYLE = {
    1: {"label": "Normal", "color": "#2E7D32", "desc": "The CTG pattern is consistent with normal fetal well-being."},
    2: {"label": "Suspect", "color": "#F9A825", "desc": "The CTG pattern shows some abnormal features and warrants closer monitoring."},
    3: {"label": "Pathological", "color": "#C62828", "desc": "The CTG pattern shows features associated with fetal compromise and needs urgent clinical attention."},
}


@app.route("/")
def index():
    form_fields = []
    for feat in FEATURES:
        label, helptext = FEATURE_INFO.get(feat, (feat.replace("_", " ").title(), ""))
        rng = FEATURE_RANGES[feat]
        form_fields.append({
            "name": feat,
            "label": label,
            "help": helptext,
            "min": rng["min"],
            "max": rng["max"],
            "default": rng["median"],
        })
    return render_template("index.html", form_fields=form_fields)


@app.route("/dashboard")
def dashboard():
    return render_template(
        "dashboard.html",
        metadata=metadata,
        class_style=CLASS_STYLE,
        top_features=sorted(
            metadata["feature_importances"].items(), key=lambda x: x[1], reverse=True
        )[:8],
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        row = [float(data[feat]) for feat in FEATURES]
    except (KeyError, ValueError, TypeError) as e:
        return jsonify({"error": f"Invalid input: {e}"}), 400

    X = pd.DataFrame([row], columns=FEATURES)
    pred_class = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    classes = model.classes_

    probabilities = {
        CLASS_STYLE[int(c)]["label"]: round(float(p) * 100, 2)
        for c, p in zip(classes, proba)
    }

    result = {
        "prediction": pred_class,
        "label": CLASS_STYLE[pred_class]["label"],
        "color": CLASS_STYLE[pred_class]["color"],
        "description": CLASS_STYLE[pred_class]["desc"],
        "probabilities": probabilities,
    }
    return jsonify(result)


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
