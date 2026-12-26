"""Synthetic data with a known answer, so tests check results and not just that code runs."""

import numpy as np
import pandas as pd
import pytest

N_GENES = 300
SIGNAL = [f"SIGNAL{i}" for i in range(10)]


@pytest.fixture(scope="session")
def dataset():
    """60 samples of counts. The first 10 genes are 4 times higher in the 'case' group."""
    rng = np.random.default_rng(0)
    genes = SIGNAL + [f"GENE{i}" for i in range(N_GENES - len(SIGNAL))]
    samples = [f"S{i}" for i in range(60)]
    labels = pd.Series(["case", "control"] * 30, index=samples, name="group")
    mean = np.tile(rng.uniform(50, 500, N_GENES), (60, 1))
    mean[(labels == "case").to_numpy(), : len(SIGNAL)] *= 4
    depth = rng.uniform(0.5, 2, (60, 1))
    counts = rng.poisson(mean * depth * rng.lognormal(0, 0.2, mean.shape))
    return pd.DataFrame(counts, index=samples, columns=genes), labels
