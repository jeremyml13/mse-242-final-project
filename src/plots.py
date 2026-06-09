"""Plotting helpers for project outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA


def plot_cluster_pca(features: pd.DataFrame, assignments: pd.Series, path: str | Path, title: str) -> None:
    """Save a two-dimensional PCA scatter plot colored by cluster."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(features)
    plot_df = pd.DataFrame(coords, index=features.index, columns=["PC1", "PC2"])
    plot_df["cluster"] = assignments.astype(str)
    plt.figure(figsize=(9, 6))
    sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", s=70)
    for ticker, row in plot_df.iterrows():
        plt.text(row["PC1"], row["PC2"], ticker, fontsize=8, alpha=0.8)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_dendrogram(features: pd.DataFrame, path: str | Path, method: str = "ward") -> None:
    """Save a hierarchical clustering dendrogram."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    linked = linkage(features, method=method)
    plt.figure(figsize=(12, 6))
    dendrogram(linked, labels=features.index.tolist(), leaf_rotation=90)
    plt.title("Hierarchical Clustering Dendrogram")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_cumulative_returns(returns: pd.DataFrame, path: str | Path) -> None:
    """Save cumulative return curves for each strategy method."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cumulative = (1.0 + returns.fillna(0.0)).cumprod() - 1.0
    plt.figure(figsize=(11, 6))
    cumulative.plot(ax=plt.gca())
    plt.title("Out-of-Sample Cumulative Returns")
    plt.ylabel("Cumulative return")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

    
