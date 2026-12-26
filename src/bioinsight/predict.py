"""Load the trained lung model and score new samples."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from bioinsight.data.io import DataError, guess_scale

# Counts per million is a share of the whole transcriptome, so a file with only a
# handful of genes would give wrong values even if it contained every model gene.
MIN_GENES = 10_000


@dataclass
class Predictor:
    pipeline: Pipeline
    card: dict

    @classmethod
    def load(cls, model_dir: Path) -> "Predictor":
        # joblib files can run code when opened. Only load files this project wrote.
        pipeline = joblib.load(model_dir / "lung_subtype.joblib")
        return cls(pipeline, json.loads((model_dir / "lung_subtype.json").read_text()))

    def predict(self, counts: pd.DataFrame) -> pd.DataFrame:
        if guess_scale(counts) != "counts":
            raise DataError("The model needs raw counts, but these values look log-transformed.")
        if counts.shape[1] < MIN_GENES:
            raise DataError(f"The model needs the whole transcriptome (at least {MIN_GENES:,} "
                            f"genes by symbol). This file has {counts.shape[1]:,}.")
        missing = set(self.pipeline.named_steps["select"].genes_) - set(counts.columns)
        if missing:
            examples = ", ".join(sorted(missing)[:5])
            raise DataError(f"{len(missing)} genes used by the model are missing, for example "
                            f"{examples}. Use GENCODE gene symbols.")
        positive = self.card["positive_class"]
        classes = list(self.pipeline.classes_)
        probability = self.pipeline.predict_proba(counts)[:, classes.index(positive)]
        negative = next(c for c in classes if c != positive)
        return pd.DataFrame({
            "sample": counts.index,
            "prediction": [positive if p >= 0.5 else negative for p in probability],
            f"probability_{positive}": probability.round(4),
        })
