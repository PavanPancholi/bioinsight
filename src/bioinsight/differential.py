"""Differential expression between two groups."""

import numpy as np
import pandas as pd
from scipy import stats


def differential_expression(
    log_matrix: pd.DataFrame, labels: pd.Series, group: str, reference: str
) -> pd.DataFrame:
    """Welch's t-test for every gene, with Benjamini-Hochberg adjusted p-values.

    Testing 20,000 genes at p < 0.05 gives about 1,000 false hits by chance alone. The
    adjusted value (`fdr`) controls the expected share of false hits among the genes
    called significant, so it is the column to filter on, not `p_value`.
    """
    a = log_matrix.loc[labels.index[labels == group]]
    b = log_matrix.loc[labels.index[labels == reference]]
    if len(a) < 3 or len(b) < 3:
        raise ValueError("Each group needs at least 3 samples for differential expression.")

    varying = (a.var() > 0) | (b.var() > 0)
    a, b = a.loc[:, varying], b.loc[:, varying]
    t_statistic, p_value = stats.ttest_ind(a, b, equal_var=False)
    table = pd.DataFrame(
        {
            "log2_fold_change": a.mean() - b.mean(),
            "t_statistic": t_statistic,
            "p_value": p_value,
        }
    ).dropna()
    table["fdr"] = stats.false_discovery_control(table["p_value"], method="bh")
    table.index.name = "gene"
    return table.sort_values("p_value")


def significant(table: pd.DataFrame, fdr: float = 0.05, min_fold: float = 1.0) -> pd.Series:
    """True where a gene passes both the FDR and the fold-change threshold."""
    return (table["fdr"] < fdr) & (np.abs(table["log2_fold_change"]) >= min_fold)
