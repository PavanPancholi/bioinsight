"""Read expression matrices and sample labels, and reject input we cannot trust.

Files store genes in rows and samples in columns, which is the usual layout in GEO.
Everything inside the package uses samples in rows and genes in columns, which is
what scikit-learn expects. `read_expression` does that flip once, here.
"""

import re
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd


class DataError(ValueError):
    """The user's file has a problem. The message is safe to show to them."""


def read_table(source: str | Path | IO, name: str | None = None) -> pd.DataFrame:
    """Read a CSV or TSV (optionally gzipped), using the first column as the index."""
    filename = str(name or source).lower()
    compression = "gzip" if filename.endswith(".gz") else None
    stem = filename.removesuffix(".gz")
    if not stem.endswith((".csv", ".tsv", ".txt")):
        raise DataError("Unsupported file type. Use .csv, .tsv or .txt, optionally gzipped.")
    separator = "," if stem.endswith(".csv") else "\t"
    try:
        return pd.read_csv(source, sep=separator, index_col=0, compression=compression)
    except (ValueError, OSError, EOFError) as error:
        raise DataError(f"Could not read the file as a table: {error}") from error


def read_expression(source: str | Path | IO, name: str | None = None) -> pd.DataFrame:
    """Return a clean samples x genes matrix from a genes x samples file."""
    return clean_expression(read_table(source, name))


def clean_expression(genes_by_samples: pd.DataFrame) -> pd.DataFrame:
    """Coerce to numbers, drop unusable genes, merge repeated genes, and transpose."""
    if genes_by_samples.shape[1] < 2:
        raise DataError("Need a gene column followed by at least two sample columns.")
    if genes_by_samples.columns.duplicated().any():
        raise DataError("Sample names in the header must be unique.")

    values = genes_by_samples.apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)

    empty_samples = values.columns[values.isna().all()]
    if len(empty_samples):
        raise DataError(f"These columns hold no numbers: {', '.join(map(str, empty_samples[:5]))}")

    # Genes with any missing value are dropped, not imputed: with tens of thousands
    # of genes, losing a few is safer than inventing measurements.
    values = values[values.index.notna()].dropna()
    if values.empty:
        raise DataError("No gene has a numeric value in every sample.")

    values.index = values.index.astype(str).str.strip()
    # Several probes can measure one gene. Averaging gives each gene one row.
    values = values.groupby(level=0, sort=False).mean()

    matrix = values.T
    matrix.index = matrix.index.astype(str)
    matrix.index.name, matrix.columns.name = "sample", None
    return matrix


def read_labels(source: str | Path | IO, name: str | None = None) -> pd.Series:
    """Read a two-column table: sample name, then group."""
    table = read_table(source, name)
    if table.shape[1] < 1:
        raise DataError("The label file needs two columns: sample and group.")
    labels = table.iloc[:, 0].dropna().astype(str).str.strip()
    labels.index = labels.index.astype(str)
    if labels.index.duplicated().any():
        raise DataError("Each sample may appear only once in the label file.")
    return labels.rename("group")


def align(matrix: pd.DataFrame, labels: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Keep only samples present in both inputs, in the same order."""
    shared = matrix.index.intersection(labels.index)
    if len(shared) < 4:
        raise DataError(f"Only {len(shared)} samples appear in both files. Check the sample names.")
    return matrix.loc[shared], labels.loc[shared]


def guess_scale(matrix: pd.DataFrame) -> str:
    """Return 'counts' or 'log'. Log2 expression rarely exceeds 25; raw counts always do."""
    values = matrix.to_numpy()
    return "counts" if values.min() >= 0 and values.max() > 50 else "log"


SAMPLE_LINE = re.compile(r"^#(GSM\d+) = Value for GSM\d+: .*?(Normal|High-fat) diet (\d+) weeks")


def read_soft(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read GDS6000 in GEO's SOFT format, as used by the original Gene-Expression-Pipeline.

    Returns the cleaned matrix and a table with the diet and week of each sample.
    """
    metadata: dict[str, dict] = {}
    header_lines = 0
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            header_lines += 1
            if match := SAMPLE_LINE.match(line):
                metadata[match[1]] = {"diet": match[2], "week": int(match[3])}
            if line.startswith("!dataset_table_begin"):
                break
        else:
            raise DataError("No expression table found in this SOFT file.")
    table = pd.read_csv(path, sep="\t", skiprows=header_lines, comment="!", low_memory=False)
    samples = [column for column in table.columns if column in metadata]
    matrix = clean_expression(table.set_index("IDENTIFIER")[samples])
    return matrix, pd.DataFrame.from_dict(metadata, orient="index").loc[matrix.index]
