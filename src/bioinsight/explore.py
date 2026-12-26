"""Quality control, PCA and clustering."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from bioinsight.config import RANDOM_SEED


def quality_control(raw: pd.DataFrame, normalised: pd.DataFrame) -> pd.DataFrame:
    """Per-sample QC. A sample is flagged when it correlates unusually badly with the rest.

    "Unusually" means more than 3 robust standard deviations below the median, using the
    median absolute deviation so that the outliers do not hide themselves.
    """
    correlation = np.corrcoef(normalised.to_numpy())
    np.fill_diagonal(correlation, np.nan)
    typical = np.nanmedian(correlation, axis=1)
    centre = np.median(typical)
    spread = 1.4826 * np.median(np.abs(typical - centre))
    return pd.DataFrame(
        {
            "total_signal": raw.sum(axis=1),
            "genes_detected": (raw > 0).sum(axis=1),
            "median_correlation": typical,
            "outlier": typical < centre - 3 * max(spread, 1e-6),
        },
        index=raw.index,
    )


@dataclass
class PCAResult:
    scores: pd.DataFrame
    explained: np.ndarray
    loadings: pd.DataFrame


def run_pca(matrix: pd.DataFrame, n_components: int = 10) -> PCAResult:
    """PCA on z-scored genes, so highly expressed genes do not dominate."""
    scaled = StandardScaler().fit_transform(matrix)
    pca = PCA(n_components=min(n_components, *scaled.shape), random_state=RANDOM_SEED)
    scores = pca.fit_transform(scaled)
    names = [f"PC{i + 1}" for i in range(scores.shape[1])]
    return PCAResult(
        scores=pd.DataFrame(scores, index=matrix.index, columns=names),
        explained=pca.explained_variance_ratio_,
        loadings=pd.DataFrame(pca.components_.T, index=matrix.columns, columns=names),
    )


@dataclass
class ClusterResult:
    assignments: pd.Series
    silhouettes: dict[int, float]
    agreement: float | None  # adjusted Rand index against known groups


def cluster_samples(
    scores: pd.DataFrame, labels: pd.Series | None = None, max_clusters: int = 6
) -> ClusterResult:
    """k-means on principal components, choosing k by silhouette score.

    Labels are used only afterwards, to measure how well the clusters match known groups.
    """
    fits, silhouettes = {}, {}
    for k in range(2, min(max_clusters, len(scores) - 1) + 1):
        fits[k] = KMeans(k, n_init=10, random_state=RANDOM_SEED).fit_predict(scores)
        silhouettes[k] = float(silhouette_score(scores, fits[k]))
    best = max(silhouettes, key=silhouettes.get)
    assignments = pd.Series(fits[best], index=scores.index, name="cluster")
    agreement = None
    if labels is not None:
        agreement = float(adjusted_rand_score(labels.loc[scores.index], assignments))
    return ClusterResult(assignments, silhouettes, agreement)


def cluster_order(matrix: pd.DataFrame) -> tuple[list, list]:
    """Row and column order for a heatmap, from average-linkage hierarchical clustering."""
    rows = leaves_list(linkage(matrix, method="average"))
    columns = leaves_list(linkage(matrix.T, method="average"))
    return list(matrix.index[rows]), list(matrix.columns[columns])
