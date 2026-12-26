import numpy as np
import pandas as pd
import pytest

from bioinsight.differential import differential_expression, significant
from bioinsight.explore import cluster_samples, quality_control, run_pca
from bioinsight.preprocess import GeneSelector, log_cpm, normalise, quantile_normalise
from conftest import SIGNAL


def test_log_cpm_removes_sequencing_depth(dataset):
    counts, _ = dataset
    pd.testing.assert_frame_equal(log_cpm(counts), log_cpm(counts * 7))


def test_log_cpm_rejects_negative_and_empty_samples():
    with pytest.raises(ValueError, match="negative"):
        log_cpm(pd.DataFrame([[1, -1]]))
    with pytest.raises(ValueError, match="no counts"):
        log_cpm(pd.DataFrame([[1, 1], [0, 0]]))


def test_quantile_normalisation_gives_equal_distributions():
    matrix = pd.DataFrame(np.random.default_rng(0).normal([[0], [5]], 1, (2, 100)))
    result = np.sort(quantile_normalise(matrix).to_numpy(), axis=1)
    np.testing.assert_allclose(result[0], result[1])


def test_unknown_normalisation():
    with pytest.raises(ValueError, match="Unknown normalisation"):
        normalise(pd.DataFrame(), "magic")


def test_gene_selector_remembers_training_genes():
    train = pd.DataFrame({"flat": [1, 1, 1], "low": [0, 0.1, 0], "high": [0, 5, 9]})
    selector = GeneSelector(n_genes=1).fit(train)
    test = pd.DataFrame({"flat": [0, 99], "low": [0, 99], "high": [1, 1]})
    assert list(selector.transform(test).columns) == ["high"]
    with pytest.raises(ValueError, match="missing"):
        selector.transform(test.drop(columns="high"))


def test_differential_expression_finds_the_planted_genes(dataset):
    counts, labels = dataset
    table = differential_expression(log_cpm(counts), labels, "case", "control")
    assert set(table.index[significant(table)]) == set(SIGNAL)
    assert (table.loc[SIGNAL, "log2_fold_change"] > 1).all()


def test_fdr_controls_false_positives_on_noise():
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.normal(size=(40, 5000)))
    labels = pd.Series(["a", "b"] * 20)
    table = differential_expression(noise, labels, "a", "b")
    assert (table["p_value"] < 0.05).sum() > 150  # raw p-values mislead
    assert (table["fdr"] < 0.05).sum() <= 2


def test_pca_and_clustering_recover_groups(dataset):
    counts, labels = dataset
    pca = run_pca(log_cpm(counts)[SIGNAL])
    assert pca.explained[0] > 0.5
    clusters = cluster_samples(pca.scores.iloc[:, :2], labels)
    assert clusters.assignments.nunique() == 2
    assert clusters.agreement > 0.9


def test_quality_control_flags_a_scrambled_sample(dataset):
    counts, _ = dataset
    broken = counts.copy()
    broken.iloc[0] = np.random.default_rng(0).permutation(broken.iloc[0])
    quality = quality_control(broken, log_cpm(broken))
    assert quality["outlier"].iloc[0]
    assert quality["median_correlation"].idxmin() == broken.index[0]
    assert quality["outlier"].mean() < 0.1
