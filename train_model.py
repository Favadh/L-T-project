"""Train and export the Car Segmentation K-Means model bundle."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "jkcars.csv"
DATA_URL = "https://raw.githubusercontent.com/jiss-sngce/CO_3/main/jkcars.csv"
MODEL_DIR = BASE_DIR / "model"
BUNDLE_PATH = MODEL_DIR / "car_segmentation_bundle.joblib"

FEATURE_COLUMNS = ["Volume", "Weight", "CO2"]
REQUIRED_COLUMNS = ["Car", "Model", *FEATURE_COLUMNS]


def build_segment_names(best_k: int) -> list[str]:
    """Generate human-readable segment labels ordered from lowest to highest CO2."""
    if best_k == 2:
        return ["Lower-CO2 group", "Higher-CO2 group"]
    names = []
    for cluster_id in range(best_k):
        if cluster_id == 0:
            names.append("Lowest-CO2 group")
        elif cluster_id == best_k - 1:
            names.append("Highest-CO2 group")
        else:
            names.append(f"Intermediate-CO2 group {cluster_id}")
    return names


def build_recommendations(best_k: int, segment_names: list[str]) -> dict[int, str]:
    """Map each ordered cluster ID to its domain recommendation."""
    recs: dict[int, str] = {}
    for cid, name in enumerate(segment_names):
        if cid == 0:
            recs[cid] = (
                "Highlight these models for buyers prioritizing lower tailpipe CO2 emissions. "
                "Use their engine-volume and weight profiles as efficiency benchmarks."
            )
        elif cid == best_k - 1:
            recs[cid] = (
                "Prioritize these models for an engineering review of powertrain efficiency "
                "and vehicle weight while preserving safety, performance, and standards."
            )
        else:
            recs[cid] = (
                "Compare models within this group to see whether engine volume, vehicle weight, "
                "or both drive emissions, and target model-specific optimizations."
            )
    return recs


def train_and_save() -> dict:
    """Load data, train scaler/KMeans/PCA, and persist the model bundle."""
    source = DATA_PATH if DATA_PATH.exists() else DATA_URL
    df = pd.read_csv(source)
    df.columns = df.columns.str.strip()

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    car_data = df[REQUIRED_COLUMNS].copy()
    for col in FEATURE_COLUMNS:
        car_data[col] = pd.to_numeric(car_data[col], errors="coerce")

    car_data = car_data.dropna(subset=FEATURE_COLUMNS).copy()
    car_data = car_data[(car_data[FEATURE_COLUMNS] >= 0).all(axis=1)].reset_index(drop=True)

    if len(car_data) < 3:
        raise ValueError("At least 3 valid car records are required for clustering.")

    scaler = StandardScaler()
    X = scaler.fit_transform(car_data[FEATURE_COLUMNS])

    k_values = list(range(2, min(11, len(car_data))))
    evaluation = []
    for k in k_values:
        candidate = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = candidate.fit_predict(X)
        sil = (
            float(silhouette_score(X, labels))
            if 1 < len(np.unique(labels)) < len(car_data)
            else None
        )
        evaluation.append(
            {
                "k": k,
                "inertia": round(float(candidate.inertia_), 3),
                "silhouette": round(sil, 4) if sil is not None else None,
            }
        )

    valid_evals = [row for row in evaluation if row["silhouette"] is not None]
    if not valid_evals:
        raise ValueError("Unable to compute a valid silhouette score.")

    best_k = max(valid_evals, key=lambda row: row["silhouette"])["k"]

    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    raw_ids = kmeans.fit_predict(X)

    centres = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=FEATURE_COLUMNS,
    )
    centres["Original_Cluster"] = range(best_k)
    cluster_order = centres.sort_values("CO2")["Original_Cluster"].tolist()
    cluster_id_map = {old_id: new_id for new_id, old_id in enumerate(cluster_order)}

    segment_names = build_segment_names(best_k)
    recommendations = build_recommendations(best_k, segment_names)

    car_data["Cluster"] = pd.Series(raw_ids).map(cluster_id_map)
    car_data["Segment"] = car_data["Cluster"].map(
        {i: name for i, name in enumerate(segment_names)}
    )

    pca = PCA(n_components=2)
    points = pca.fit_transform(X)
    car_data["PC1"] = np.round(points[:, 0], 4)
    car_data["PC2"] = np.round(points[:, 1], 4)

    summary_df = (
        car_data.groupby("Cluster")
        .agg(
            Cars=("CO2", "size"),
            Avg_Volume=("Volume", "mean"),
            Avg_Weight=("Weight", "mean"),
            Avg_CO2=("CO2", "mean"),
            Min_CO2=("CO2", "min"),
            Max_CO2=("CO2", "max"),
        )
        .round(2)
    )
    summary_df["Car_Share_Pct"] = (summary_df["Cars"] / len(car_data) * 100).round(1)
    summary_df["Segment"] = [segment_names[i] for i in summary_df.index]
    summary_df["Recommendation"] = [recommendations[i] for i in summary_df.index]

    # Ordered centroids in original units
    ordered_centroids = []
    for new_id in range(best_k):
        old_id = next(k for k, v in cluster_id_map.items() if v == new_id)
        row = centres.loc[centres["Original_Cluster"] == old_id].iloc[0]
        ordered_centroids.append(
            {
                "cluster": new_id,
                "segment": segment_names[new_id],
                "volume": round(float(row["Volume"]), 1),
                "weight": round(float(row["Weight"]), 1),
                "co2": round(float(row["CO2"]), 1),
            }
        )

    correlation = car_data[FEATURE_COLUMNS].corr().round(3).to_dict()
    feature_stats = car_data[FEATURE_COLUMNS].describe().round(2).to_dict()

    bundle = {
        "feature_columns": FEATURE_COLUMNS,
        "scaler": scaler,
        "kmeans": kmeans,
        "pca": pca,
        "best_k": best_k,
        "cluster_id_map": cluster_id_map,
        "segment_names": segment_names,
        "recommendations": recommendations,
        "evaluation": evaluation,
        "pca_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "cluster_summary": summary_df.reset_index().to_dict(orient="records"),
        "centroids": ordered_centroids,
        "correlation": correlation,
        "feature_stats": feature_stats,
        "cars": car_data.to_dict(orient="records"),
        "X_scaled": X,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, BUNDLE_PATH)
    return bundle


if __name__ == "__main__":
    result = train_and_save()
    print(f"Model trained and saved to {BUNDLE_PATH}")
    print(f"Best K: {result['best_k']}")
    print("Cluster summary:")
    for row in result["cluster_summary"]:
        print(
            f"  Cluster {row['Cluster']} ({row['Segment']}): "
            f"{row['Cars']} cars ({row['Car_Share_Pct']}%), "
            f"Avg Volume={row['Avg_Volume']}, Avg Weight={row['Avg_Weight']}, Avg CO2={row['Avg_CO2']}"
        )
