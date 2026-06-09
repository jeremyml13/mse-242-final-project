"""Clustering models and cluster diagnostics."""

from __future__ import annotations

import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score


def choose_k_by_silhouette(features: pd.DataFrame, candidate_ks: list[int]) -> tuple[int, pd.DataFrame]:
    """Choose the number of clusters with the highest silhouette score."""
    records = []
    n_samples = len(features)
    for k in candidate_ks:
        if k < 2 or k >= n_samples:
            continue
        labels = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(features)
        score = silhouette_score(features, labels)
        records.append({"n_clusters": k, "silhouette": score})
    scores = pd.DataFrame(records)
    if scores.empty:
        raise ValueError("No valid cluster counts were available for silhouette scoring.")
    best_k = int(scores.sort_values("silhouette", ascending=False).iloc[0]["n_clusters"])
    return best_k, scores


def run_kmeans(features: pd.DataFrame, n_clusters: int, random_state: int = 42) -> pd.Series:
    """Run K-Means and return ticker-to-cluster assignments."""
    model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    labels = model.fit_predict(features)
    return pd.Series(labels, index=features.index, name="cluster")


def run_hierarchical(
    features: pd.DataFrame,
    n_clusters: int,
    linkage: str = "ward",
) -> pd.Series:
    """Run agglomerative hierarchical clustering."""
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = model.fit_predict(features)
    return pd.Series(labels, index=features.index, name="cluster")


def assignments_to_frame(assignments: pd.Series, method: str) -> pd.DataFrame:
    """Convert a cluster assignment Series to a tidy DataFrame."""
    return assignments.rename("cluster").reset_index().rename(columns={"index": "ticker"}).assign(method=method)

