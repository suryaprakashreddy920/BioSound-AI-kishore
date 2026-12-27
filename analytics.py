from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def biodiversity_metrics(recordings: pd.DataFrame, species_count: int) -> dict[str, float | int]:
    if recordings.empty:
        return {
            "total_recordings": 0,
            "observations": 0,
            "species_observed": 0,
            "biodiversity_index": 0.0,
            "demo_recordings": 0,
            "model_recordings": 0,
        }
    counts = recordings["predicted_species"].value_counts()
    observed = len(counts)
    proportions = counts.to_numpy(dtype=float) / max(int(counts.sum()), 1)
    shannon = float(-np.sum(proportions * np.log(proportions + 1e-12)))
    denominator = np.log(max(int(species_count), 2))
    scaled_index = float(np.clip(100 * shannon / denominator, 0, 100))
    modes = recordings.get("prediction_mode", pd.Series(dtype=str))
    return {
        "total_recordings": int(len(recordings)),
        "observations": int(len(recordings)),
        "species_observed": int(observed),
        "biodiversity_index": scaled_index,
        "demo_recordings": int((modes == "demo").sum()),
        "model_recordings": int((modes == "trained-model").sum()),
    }


def species_counts(recordings: pd.DataFrame) -> pd.DataFrame:
    if recordings.empty:
        return pd.DataFrame(columns=["predicted_species", "prediction_mode", "observations"])
    return (
        recordings.groupby(["predicted_species", "prediction_mode"], dropna=False)
        .size()
        .rename("observations")
        .reset_index()
        .sort_values("observations", ascending=False)
    )


def observation_trend(recordings: pd.DataFrame, *, frequency: str = "D") -> pd.DataFrame:
    if recordings.empty:
        return pd.DataFrame(columns=["period", "observations"])
    dates = pd.to_datetime(recordings["uploaded_at"], utc=True, errors="coerce").dropna()
    if dates.empty:
        return pd.DataFrame(columns=["period", "observations"])
    grouped = dates.dt.tz_convert(None).dt.to_period(frequency).value_counts().sort_index()
    return pd.DataFrame(
        {
            "period": grouped.index.astype(str),
            "observations": grouped.to_numpy(dtype=int),
        }
    )


def observation_change(recordings: pd.DataFrame, *, frequency: str = "W") -> pd.DataFrame:
    trend = observation_trend(recordings, frequency=frequency)
    if trend.empty:
        trend["change"] = pd.Series(dtype=float)
        return trend
    trend["change"] = trend["observations"].diff().fillna(0).astype(int)
    return trend


def rare_species(recordings: pd.DataFrame, species_catalog: pd.DataFrame, *, max_count: int = 1):
    observed = recordings["predicted_species"].value_counts() if not recordings.empty else pd.Series(dtype=int)
    result = species_catalog.copy()
    result["observations"] = result["common_name"].map(observed).fillna(0).astype(int)
    return result[result["observations"] <= max_count].sort_values(
        ["observations", "common_name"]
    )


def sound_clusters(
    feature_vectors: list[np.ndarray],
    *,
    number_of_clusters: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    if len(feature_vectors) < 2:
        raise ValueError("At least two recordings are needed to compare sound patterns.")
    matrix = np.vstack([np.asarray(vector, dtype=float).ravel() for vector in feature_vectors])
    if not np.isfinite(matrix).all():
        raise ValueError("Audio feature vectors contain invalid numeric values.")
    components = min(2, matrix.shape[0], matrix.shape[1])
    scaled = StandardScaler().fit_transform(matrix)
    projected = PCA(n_components=components, random_state=42).fit_transform(scaled)
    points = np.zeros((len(matrix), 2), dtype=float)
    points[:, :components] = projected
    clusters = min(max(1, int(number_of_clusters)), len(matrix))
    labels = KMeans(n_clusters=clusters, n_init=10, random_state=42).fit_predict(scaled)
    return points, labels
