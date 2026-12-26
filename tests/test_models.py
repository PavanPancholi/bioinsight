import numpy as np
import pandas as pd
import pytest

from bioinsight import tracking
from bioinsight.evaluation import (
    CVResult,
    bootstrap_interval,
    choose_model,
    cross_validate,
    fit_final,
    score,
)
from bioinsight.models import ModelSpec, gene_importance, model_specs
from conftest import SIGNAL

SPECS = {spec.name: spec for spec in model_specs(SIGNAL[:2])}
OPTIONS = {"n_genes": 50}


@pytest.mark.parametrize("name", ["markers", "logistic_l1", "logistic_l2", "random_forest", "mlp"])
def test_models_learn_a_real_signal(dataset, name):
    if name not in SPECS:
        pytest.skip("PyTorch is not installed")
    counts, labels = dataset
    result = cross_validate(SPECS[name], counts, labels, "case", OPTIONS, outer_folds=3)
    assert result.folds["roc_auc"].mean() > 0.95
    assert result.probabilities.notna().all()


def test_no_leakage_on_shuffled_labels(dataset):
    """With random labels an honest evaluation scores about 0.5. A leak would score higher."""
    counts, labels = dataset
    rng = np.random.default_rng(3)
    scores = []
    for _ in range(5):
        shuffled = pd.Series(rng.permutation(labels), index=labels.index)
        result = cross_validate(SPECS["logistic_l2"], counts, shuffled, "case", OPTIONS, 3)
        scores.append(result.folds["roc_auc"].mean())
    assert 0.35 < np.mean(scores) < 0.65


def test_training_is_reproducible(dataset):
    counts, labels = dataset
    for name in SPECS.keys() & {"logistic_l1", "random_forest", "mlp"}:
        first, second = (fit_final(SPECS[name], counts, labels, OPTIONS) for _ in range(2))
        np.testing.assert_allclose(first.predict_proba(counts), second.predict_proba(counts))


def test_importance_ranks_signal_genes_first(dataset):
    counts, labels = dataset
    for name in ("logistic_l2", "random_forest"):
        importance = gene_importance(fit_final(SPECS[name], counts, labels, OPTIONS))
        assert set(importance.index[:5]) <= set(SIGNAL)


def _result(name, aucs, is_baseline=False):
    return CVResult(ModelSpec(name, name, None, is_baseline=is_baseline),
                    pd.DataFrame({"roc_auc": aucs}), pd.Series(), pd.Series())


def test_choose_model_prefers_simple_when_scores_tie():
    results = [_result("baseline", [1.0] * 3, True), _result("simple", [0.90, 0.92, 0.94]),
               _result("complex", [0.91, 0.93, 0.95])]
    assert choose_model(results).spec.name == "simple"
    results[2] = _result("complex", [0.97, 0.98, 0.99])
    assert choose_model(results).spec.name == "complex"


def test_score_matches_hand_calculation():
    result = score(np.array([True, True, False, False]), np.array([0.9, 0.4, 0.6, 0.1]))
    assert result["roc_auc"] == 0.75
    assert result["precision"] == result["recall"] == result["f1"] == 0.5


def test_bootstrap_interval_contains_the_estimate():
    rng = np.random.default_rng(0)
    truth = np.array([True, False] * 50)
    probability = np.clip(truth * 0.3 + rng.uniform(0, 0.7, 100), 0, 1)
    low, high = bootstrap_interval(truth, probability, repeats=200)
    assert low < score(truth, probability)["roc_auc"] < high


def test_tracking_round_trip(dataset, tmp_path):
    sessions = tracking.make_session_factory(f"sqlite:///{tmp_path}/t.db")
    counts, labels = dataset
    key = tracking.fingerprint(counts, labels)
    with sessions() as session:
        tracking.record_experiment(session, "demo", key, {"seed": 1}, [
            {"model": "m", "evaluation": "external", "metric": "roc_auc", "value": 0.9}])
    with sessions() as session:
        experiment = tracking.list_experiments(session)[0]
    assert (experiment.data_fingerprint, experiment.scores[0].value) == (key, 0.9)
    assert tracking.fingerprint(counts + 1, labels) != key
