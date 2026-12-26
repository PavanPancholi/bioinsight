import gzip
import io

import numpy as np
import pandas as pd
import pytest

from bioinsight.data import io as data_io
from bioinsight.data.io import DataError
from bioinsight.data.recount import parse_attributes


def read(text: str, name: str = "x.csv"):
    return data_io.read_expression(io.BytesIO(text.encode()), name)


def test_transposes_to_samples_by_genes():
    matrix = read("gene,A,B\nTP53,1,2\nEGFR,3,4\n")
    assert list(matrix.index) == ["A", "B"]
    assert matrix.loc["B", "EGFR"] == 4


def test_averages_repeated_genes_and_drops_incomplete_ones():
    matrix = read("gene,A,B\nTP53,1,2\nTP53,3,4\nBAD,NA,1\nTEXT,x,1\n")
    assert list(matrix.columns) == ["TP53"]
    assert matrix["TP53"].tolist() == [2, 3]


def test_reads_gzipped_tsv():
    content = gzip.compress(b"gene\tA\tB\nTP53\t1\t2\n")
    assert data_io.read_expression(io.BytesIO(content), "x.tsv.gz").shape == (2, 1)


@pytest.mark.parametrize("text,name,message", [
    ("gene,A\nTP53,1\n", "x.csv", "at least two sample"),
    ("gene,A,B\nTP53,a,b\n", "x.csv", "no numbers"),
    ("gene,A,B\nTP53,1,2\n", "x.xlsx", "Unsupported file type"),
    ("", "x.csv", "Could not read"),
    ("not gzip", "x.csv.gz", "Could not read"),
])
def test_bad_files_give_a_clear_message(text, name, message):
    with pytest.raises(DataError, match=message):
        read(text, name)


def test_align_uses_shared_samples_only():
    matrix = pd.DataFrame(np.ones((5, 2)), index=list("ABCDE"))
    labels = pd.Series("x", index=list("EDCBZ"))
    aligned, groups = data_io.align(matrix, labels)
    assert list(aligned.index) == list(groups.index) == list("BCDE")


def test_align_rejects_mismatched_names():
    matrix = pd.DataFrame(np.ones((5, 2)), index=list("ABCDE"))
    with pytest.raises(DataError, match="Check the sample names"):
        data_io.align(matrix, pd.Series("x", index=list("VWXYZ")))


def test_guess_scale(dataset):
    counts, _ = dataset
    assert data_io.guess_scale(counts) == "counts"
    assert data_io.guess_scale(np.log2(counts + 1)) == "log"


def test_read_soft(tmp_path):
    path = tmp_path / "x.soft"
    path.write_text(
        "#GSM1 = Value for GSM1: fat tissue Normal diet 2 weeks rep1\n"
        "#GSM2 = Value for GSM2: fat tissue High-fat diet 4 weeks rep1\n"
        "!dataset_table_begin\nID_REF\tIDENTIFIER\tGSM1\tGSM2\n"
        "p1\tUcp1\t7.0\t9.0\np2\tUcp1\t9.0\t9.0\n!dataset_table_end\n")
    matrix, metadata = data_io.read_soft(path)
    assert matrix.loc["GSM1", "Ucp1"] == 8
    assert metadata.loc["GSM2"].tolist() == ["High-fat", 4]


def test_parse_sra_attributes():
    assert parse_attributes("age;;78|histology;;2") == {"age": "78", "histology": "2"}
