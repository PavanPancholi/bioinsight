"""Normalisation and gene selection as scikit-learn transformers.

Because these are transformers, they sit inside the model pipeline and are refitted on
the training part of every cross-validation fold. Selecting genes on the full dataset
first would leak information about the held-out samples and inflate the scores.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def log_cpm(counts: pd.DataFrame) -> pd.DataFrame:
    """log2(counts per million + 1), which removes differences in sequencing depth."""
    depth = counts.sum(axis=1)
    if (counts.to_numpy() < 0).any():
        raise ValueError("Counts cannot be negative. Is this matrix already log-transformed?")
    if (depth == 0).any():
        raise ValueError("At least one sample has no counts at all.")
    return np.log2(counts.div(depth, axis=0) * 1e6 + 1)


def quantile_normalise(matrix: pd.DataFrame) -> pd.DataFrame:
    """Give every sample the same distribution of values. Common for microarrays."""
    target = np.sort(matrix.to_numpy(), axis=1).mean(axis=0)
    ranks = matrix.rank(axis=1, method="average").to_numpy()
    values = np.interp(ranks, np.arange(1, matrix.shape[1] + 1), target)
    return pd.DataFrame(values, index=matrix.index, columns=matrix.columns)


NORMALISERS = {
    "log_cpm": log_cpm,
    "quantile": quantile_normalise,
    "none": lambda matrix: matrix,
}


def normalise(matrix: pd.DataFrame, method: str) -> pd.DataFrame:
    if method not in NORMALISERS:
        raise ValueError(f"Unknown normalisation '{method}'. Choose from {list(NORMALISERS)}.")
    return NORMALISERS[method](matrix)


class GeneSelector(TransformerMixin, BaseEstimator):
    """Keep expressed genes, then the `n_genes` most variable of them.

    Labels are never used, so this step cannot favour genes that separate the classes.
    If `genes` is given, exactly those genes are used instead.
    """

    def __init__(self, n_genes: int = 2000, min_mean: float | None = None, genes=None):
        self.n_genes = n_genes
        self.min_mean = min_mean
        self.genes = genes

    def fit(self, X: pd.DataFrame, y=None):
        if self.genes is not None:
            self.genes_ = np.array(self.genes, dtype=object)
            return self
        candidates = X
        if self.min_mean is not None:
            candidates = X.loc[:, X.mean() >= self.min_mean]
        variances = candidates.var()
        variances = variances[variances > 0]
        if variances.empty:
            raise ValueError("No gene passed the expression filter.")
        self.genes_ = variances.nlargest(self.n_genes).index.to_numpy(dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "genes_")
        missing = set(self.genes_) - set(X.columns)
        if missing:
            raise ValueError(f"{len(missing)} genes needed by the model are missing.")
        return X[self.genes_]

    def get_feature_names_out(self, input_features=None):
        return self.genes_
