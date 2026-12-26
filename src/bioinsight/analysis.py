"""Run the full exploratory analysis on one labelled dataset.

The API, the command line and the dashboard all call `analyse`, so they cannot disagree.
"""

from dataclasses import dataclass

import pandas as pd

from bioinsight.data.io import DataError, align, guess_scale
from bioinsight.differential import differential_expression, significant
from bioinsight.evaluation import CVResult, cross_validate
from bioinsight.explore import (
    ClusterResult,
    PCAResult,
    cluster_samples,
    quality_control,
    run_pca,
)
from bioinsight.models import model_specs
from bioinsight.preprocess import GeneSelector, normalise

FDR = 0.05
MIN_LOG2_FOLD = 1.0
# With fewer samples than this per group, cross-validated scores are mostly noise.
MIN_GROUP_FOR_ML = 10


@dataclass
class AnalysisResult:
    name: str
    group: str
    reference: str
    normalisation: str
    labels: pd.Series
    expression: pd.DataFrame  # normalised, samples x genes
    quality: pd.DataFrame
    pca: PCAResult
    clusters: ClusterResult
    differential: pd.DataFrame
    models: list[CVResult]
    notes: list[str]

    @property
    def significant_genes(self) -> pd.DataFrame:
        table = self.differential
        return table[significant(table, FDR, MIN_LOG2_FOLD)]

    def summary(self) -> dict:
        """The headline numbers as plain JSON types."""
        hits = self.significant_genes
        return {
            "name": self.name,
            "comparison": f"{self.group} vs {self.reference}",
            "normalisation": self.normalisation,
            "samples": len(self.labels),
            "group_sizes": {str(k): int(v) for k, v in self.labels.value_counts().items()},
            "genes_tested": len(self.differential),
            "genes_higher": int((hits["log2_fold_change"] > 0).sum()),
            "genes_lower": int((hits["log2_fold_change"] < 0).sum()),
            "outlier_samples": list(self.quality.index[self.quality["outlier"]]),
            "pc1_variance": round(float(self.pca.explained[0]), 4),
            "clusters": int(self.clusters.assignments.nunique()),
            "cluster_agreement": round(self.clusters.agreement, 4),
            "top_genes": [
                {"gene": gene, "log2_fold_change": round(float(row.log2_fold_change), 3),
                 "fdr": float(row.fdr)}
                for gene, row in hits.head(20).iterrows()
            ],
            "models": [
                {"name": result.spec.title,
                 **{m: round(float(result.folds[m].mean()), 4)
                    for m in ("roc_auc", "precision", "recall", "f1")}}
                for result in self.models
            ],
            "notes": self.notes,
        }


def analyse(matrix: pd.DataFrame, labels: pd.Series, group: str | None = None,
            reference: str | None = None, name: str = "dataset",
            normalisation: str = "auto", with_models: bool = True) -> AnalysisResult:
    matrix, labels = align(matrix, labels)
    groups = sorted(labels.unique())
    if len(groups) < 2:
        raise DataError("The label file needs at least two different groups.")
    if group is None:
        group = next(g for g in reversed(groups) if g != reference)
    if reference is None:
        reference = next(g for g in groups if g != group)
    for wanted in (group, reference):
        if wanted not in groups:
            raise DataError(f"Group '{wanted}' is not in the label file. Found: {groups}.")
    if group == reference:
        raise DataError("Choose two different groups to compare.")

    keep = labels.isin([group, reference])
    matrix, labels = matrix[keep], labels[keep]
    sizes = labels.value_counts()
    if sizes.min() < 3:
        raise DataError(f"Each group needs at least 3 samples. Found: {sizes.to_dict()}.")

    if normalisation == "auto":
        normalisation = "log_cpm" if guess_scale(matrix) == "counts" else "quantile"
    try:
        expression = normalise(matrix, normalisation)
    except ValueError as error:
        raise DataError(str(error)) from error
    if normalisation == "log_cpm":
        expression = expression.loc[:, expression.mean() >= 1.0]
    expression = expression.loc[:, expression.var() > 0]
    if expression.shape[1] < 2:
        raise DataError("Fewer than two genes vary between samples after filtering.")

    variable = GeneSelector(2000).fit_transform(expression)
    pca = run_pca(variable)
    clusters = cluster_samples(pca.scores.iloc[:, :5], labels)
    differential = differential_expression(expression, labels, group, reference)

    notes, models = [], []
    if with_models and sizes.min() >= MIN_GROUP_FOR_ML:
        options = {"normalisation": normalisation, "n_genes": 1000,
                   "min_mean": 1.0 if normalisation == "log_cpm" else None}
        # Boosting and the neural network are left to `bioinsight train`: they take
        # minutes and rarely help on datasets of upload size.
        quick = [spec for spec in model_specs(deep=False) if spec.name != "boosting"]
        models = [cross_validate(spec, matrix, labels, group, options) for spec in quick]
        if sizes.min() < 30:
            notes.append("Fewer than 30 samples in a group: treat model scores as rough estimates.")
    elif with_models:
        notes.append(f"Models were skipped: each group needs at least {MIN_GROUP_FOR_ML} samples.")
    return AnalysisResult(name, group, reference, normalisation, labels, expression,
                          quality_control(matrix, expression), pca, clusters, differential,
                          models, notes)
