"""Create the small example files in examples/.

  python scripts/make_examples.py path/to/GDS6000_full.soft

The mouse file is the dataset of the original Gene-Expression-Pipeline project. The lung
file is a random subset of the Uppsala cohort. Both are cut down so they fit in git.
"""

import sys
from pathlib import Path

from bioinsight.config import DATA_DIR, MODEL_DIR, RANDOM_SEED
from bioinsight.data.io import read_soft
from bioinsight.data.recount import load
from bioinsight.predict import Predictor
from bioinsight.preprocess import log_cpm

OUT = Path("examples")


def save(matrix, labels, name: str, float_format: str | None = None) -> None:
    matrix.T.to_csv(OUT / f"{name}_expression.csv.gz", index_label="gene",
                    float_format=float_format)
    labels.rename("group").to_csv(OUT / f"{name}_labels.csv", index_label="sample")


matrix, metadata = read_soft(sys.argv[1])
save(matrix, metadata["diet"], "mouse_diet", "%.3f")

counts, labels = load(DATA_DIR, "uppsala")
chosen = labels.groupby(labels).sample(20, random_state=RANDOM_SEED).index.sort_values()
# Keep every gene the trained model needs, so the file also works for predictions.
model_genes = Predictor.load(MODEL_DIR).pipeline.named_steps["select"].genes_
keep = (log_cpm(counts).mean() >= 1.0) | counts.columns.isin(model_genes)
save(counts.loc[chosen, keep], labels.loc[chosen], "lung")
