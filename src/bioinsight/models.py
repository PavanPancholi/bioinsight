"""The models we compare, each a full pipeline from raw matrix to probability."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from bioinsight.config import RANDOM_SEED
from bioinsight.preprocess import GeneSelector, normalise


@dataclass
class ModelSpec:
    name: str
    title: str
    estimator: BaseEstimator
    grid: dict = field(default_factory=dict)
    is_baseline: bool = False
    marker_genes: list[str] | None = None


def model_specs(marker_genes: list[str] | None = None, deep: bool = True) -> list[ModelSpec]:
    """Models from simplest to most complex. Model selection relies on this order."""
    specs = [
        ModelSpec("majority", "Majority class", DummyClassifier(strategy="prior"),
                  is_baseline=True)
    ]
    if marker_genes:
        specs.append(
            ModelSpec("markers", "Known marker genes only", LogisticRegression(max_iter=2000),
                      is_baseline=True, marker_genes=marker_genes)
        )
    specs += [
        ModelSpec(
            "logistic_l1", "Logistic regression (L1)",
            LogisticRegression(l1_ratio=1, solver="newton-cd"),
            {"classifier__alpha": [3, 10, 30]},
        ),
        ModelSpec(
            "logistic_l2", "Logistic regression (L2)",
            LogisticRegression(max_iter=5000),
            {"classifier__alpha": [100, 1000, 10000]},
        ),
        ModelSpec(
            "random_forest", "Random forest",
            RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=RANDOM_SEED),
            {"classifier__min_samples_leaf": [1, 5]},
        ),
        ModelSpec(
            "boosting", "Gradient boosting",
            HistGradientBoostingClassifier(max_iter=150, max_features=0.1,
                                           random_state=RANDOM_SEED),
            {"classifier__learning_rate": [0.05, 0.1]},
        ),
    ]
    if deep:
        try:
            from bioinsight.neural import TorchMLP
        except ImportError:
            return specs
        specs.append(
            ModelSpec("mlp", "Neural network (PyTorch)", TorchMLP(random_state=RANDOM_SEED),
                      {"classifier__weight_decay": [1e-2, 1e-1]})
        )
    return specs


def build_pipeline(spec: ModelSpec, normalisation: str = "log_cpm", n_genes: int = 2000,
                   min_mean: float | None = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("normalise", FunctionTransformer(normalise, kw_args={"method": normalisation})),
            ("select", GeneSelector(n_genes, min_mean, spec.marker_genes)),
            ("scale", StandardScaler()),
            ("classifier", spec.estimator),
        ]
    )


def gene_importance(pipeline: Pipeline) -> pd.Series | None:
    """Importance per gene. Signed (towards the second class) for linear models only."""
    genes = pipeline.named_steps["select"].genes_
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "coef_"):
        values = classifier.coef_[0]
    elif hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
    else:
        return None
    series = pd.Series(values, index=genes, name="importance")
    return series.iloc[np.argsort(-series.abs().to_numpy(), kind="stable")]
