"""Flask web application for the L&T Car Segmentation K-Means model."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from train_model import BUNDLE_PATH, FEATURE_COLUMNS, train_and_save

app = Flask(__name__)


def load_bundle() -> dict:
    """Load the trained model bundle, or train it if not yet present."""
    if not Path(BUNDLE_PATH).exists():
        return train_and_save()
    return joblib.load(BUNDLE_PATH)


BUNDLE = load_bundle()


@app.get("/")
def index():
    """Serve the main interactive dashboard."""
    return render_template("index.html")


@app.get("/api/health")
def health():
    """Simple health-check endpoint."""
    return jsonify({"status": "ok", "best_k": BUNDLE["best_k"]})


@app.get("/api/overview")
def overview():
    """Return model metadata, cluster profiles, evaluation metrics, and dataset records."""
    return jsonify(
        {
            "best_k": BUNDLE["best_k"],
            "pca_variance_ratio": BUNDLE["pca_variance_ratio"],
            "evaluation": BUNDLE["evaluation"],
            "cluster_summary": BUNDLE["cluster_summary"],
            "centroids": BUNDLE["centroids"],
            "correlation": BUNDLE["correlation"],
            "feature_stats": BUNDLE["feature_stats"],
            "cars": BUNDLE["cars"],
        }
    )


@app.post("/api/predict")
def predict():
    """Predict the CO2 segment and PCA coordinates for a given car specification."""
    payload = request.get_json(silent=True) or {}

    try:
        volume = float(payload.get("volume", payload.get("Volume")))
        weight = float(payload.get("weight", payload.get("Weight")))
        co2 = float(payload.get("co2", payload.get("CO2")))
    except (TypeError, ValueError):
        return (
            jsonify(
                {
                    "error": "Please provide valid numeric values for volume, weight, and co2."
                }
            ),
            400,
        )

    if any(np.isnan(v) or np.isinf(v) or v < 0 for v in (volume, weight, co2)):
        return (
            jsonify({"error": "Volume, weight, and CO2 must be non-negative numbers."}),
            400,
        )

    car_name = str(payload.get("car", "")).strip() or "Custom"
    model_name = str(payload.get("model", "")).strip() or "Vehicle"

    features_df = pd.DataFrame(
        [[volume, weight, co2]], columns=FEATURE_COLUMNS
    )
    scaled = BUNDLE["scaler"].transform(features_df)

    raw_cluster = int(BUNDLE["kmeans"].predict(scaled)[0])
    cluster_id = int(BUNDLE["cluster_id_map"][raw_cluster])
    segment = BUNDLE["segment_names"][cluster_id]
    recommendation = BUNDLE["recommendations"][cluster_id]
    centroid = BUNDLE["centroids"][cluster_id]

    pca_point = BUNDLE["pca"].transform(scaled)[0]

    # Find 3 nearest cars in standardized feature space
    distances = np.linalg.norm(BUNDLE["X_scaled"] - scaled[0], axis=1)
    nearest_idx = np.argsort(distances)[:3]
    nearest_cars = []
    for idx in nearest_idx:
        c = dict(BUNDLE["cars"][int(idx)])
        c["distance"] = round(float(distances[int(idx)]), 3)
        nearest_cars.append(c)

    return jsonify(
        {
            "input": {
                "car": car_name,
                "model": model_name,
                "volume": volume,
                "weight": weight,
                "co2": co2,
            },
            "cluster": cluster_id,
            "segment": segment,
            "recommendation": recommendation,
            "centroid": centroid,
            "pca_coords": {
                "pc1": round(float(pca_point[0]), 4),
                "pc2": round(float(pca_point[1]), 4),
            },
            "nearest_cars": nearest_cars,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
