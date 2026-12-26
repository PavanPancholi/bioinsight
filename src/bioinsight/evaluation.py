"""Metrics, nested cross-validation, model choice and testing on an independent cohort."""

import logging
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from bioinsight.config import RANDOM_SEED
from bioinsight.models import ModelSpec, build_pipeline, gene_importance

log = logging.getLogger(__name__)

METRICS = ["roc_auc", "average_precision", "balanced_accuracy", "accuracy",
           "precision", "recall", "f1"]


def score(is_positive: np.ndarray, probability: np.ndarray, threshold: float = 0.5) -> dict:
    predicted = probability >= threshold
    return {
        "roc_auc": roc_auc_score(is_positive, probability),
        "average_precision": average_precision_score(is_positive, probability),
        "balanced_accuracy": balanced_accuracy_score(is_positive, predicted),
        "accuracy": accuracy_score(is_positive, predicted),
        "precision": precision_score(is_positive, predicted, zero_division=0),
        "recall": recall_score(is_positive, predicted, zero_division=0),
        "f1": f1_score(is_positive, predicted, zero_division=0),
    }


@dataclass
class CVResult:
    spec: ModelSpec
    folds: pd.DataFrame  # one row per outer fold, one column per metric
    probabilities: pd.Series  # out-of-fold probability for every sample
    gene_stability: pd.Series  # share of folds in which a gene was among the top 50


def _tuned(spec: ModelSpec, options: dict, inner_folds: int):
    pipeline = build_pipeline(spec, **options)
    if not spec.grid:
        return pipeline
    inner = StratifiedKFold(inner_folds, shuffle=True, random_state=RANDOM_SEED)
    return GridSearchCV(pipeline, spec.grid, scoring="roc_auc", cv=inner)


def _fit(spec: ModelSpec, X, y, options: dict, inner_folds: int):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
        fitted = _tuned(spec, options, inner_folds).fit(X, y)
    return getattr(fitted, "best_estimator_", fitted)


def cross_validate(spec: ModelSpec, X: pd.DataFrame, y: pd.Series, positive: str,
                   options: dict | None = None, outer_folds: int = 5,
                   inner_folds: int = 3) -> CVResult:
    """Nested cross-validation.

    The inner loop picks hyperparameters and the outer loop measures performance, so the
    data used to score a model never influenced how it was tuned.
    """
    options = options or {}
    outer = StratifiedKFold(outer_folds, shuffle=True, random_state=RANDOM_SEED)
    probabilities = pd.Series(np.nan, index=X.index, name=spec.name)
    rows, top_genes = [], []
    for train, test in outer.split(X, y):
        model = _fit(spec, X.iloc[train], y.iloc[train], options, inner_folds)
        column = list(model.classes_).index(positive)
        probability = model.predict_proba(X.iloc[test])[:, column]
        probabilities.iloc[test] = probability
        rows.append(score((y.iloc[test] == positive).to_numpy(), probability))
        importance = gene_importance(model)
        if importance is not None:
            top_genes.extend(importance[importance != 0].index[:50])
    stability = pd.Series(top_genes, dtype=object).value_counts() / outer_folds
    folds = pd.DataFrame(rows, columns=METRICS)
    log.info("%-28s ROC-AUC %.3f +/- %.3f", spec.title, folds.roc_auc.mean(), folds.roc_auc.std())
    return CVResult(spec, folds, probabilities, stability)


def fit_final(spec: ModelSpec, X: pd.DataFrame, y: pd.Series, options: dict | None = None,
              inner_folds: int = 3):
    """Tune and fit on every training sample."""
    return _fit(ModelSpec(**{**spec.__dict__, "estimator": clone(spec.estimator)}),
                X, y, options or {}, inner_folds)


def choose_model(results: list[CVResult]) -> CVResult:
    """The one-standard-error rule: the simplest model that is about as good as the best.

    A difference smaller than one standard error is noise, and a simpler model is easier
    to explain and to deploy. Baselines are for comparison and cannot be chosen.
    """
    candidates = [result for result in results if not result.spec.is_baseline]
    best = max(candidates, key=lambda result: result.folds["roc_auc"].mean())
    auc = best.folds["roc_auc"]
    cutoff = auc.mean() - auc.std() / np.sqrt(len(auc))
    return next(result for result in candidates if result.folds["roc_auc"].mean() >= cutoff)


def bootstrap_interval(is_positive: np.ndarray, probability: np.ndarray, metric: str = "roc_auc",
                       repeats: int = 2000) -> tuple[float, float]:
    """95% interval from resampling patients within each class."""
    rng = np.random.default_rng(RANDOM_SEED)
    groups = [np.flatnonzero(is_positive), np.flatnonzero(~is_positive)]
    values = []
    for _ in range(repeats):
        index = np.concatenate([rng.choice(group, len(group)) for group in groups])
        values.append(score(is_positive[index], probability[index])[metric])
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
