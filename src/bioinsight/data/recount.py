"""Download and assemble the two lung cancer cohorts from recount3.

recount3 (Wilks et al., Genome Biology 2021) processed both studies with one
alignment and quantification pipeline, so differences between the cohorts come from
the patients and laboratories and not from the software used to count genes.

Training: TCGA lung adenocarcinoma (LUAD) and lung squamous cell carcinoma (LUSC).
Test:     SRP074349 / GSE81089, 199 tumours from Uppsala University Hospital, Sweden.
"""

import logging
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

BASE_URL = "https://recount-opendata.s3.amazonaws.com/recount3/release/human"
FILES = {
    "genes.gtf.gz": "annotations/gene_sums/human.gene_sums.G026.gtf.gz",
    "luad.counts.gz": "data_sources/tcga/gene_sums/AD/LUAD/tcga.gene_sums.LUAD.G026.gz",
    "luad.meta.gz": "data_sources/tcga/metadata/AD/LUAD/tcga.tcga.LUAD.MD.gz",
    "lusc.counts.gz": "data_sources/tcga/gene_sums/SC/LUSC/tcga.gene_sums.LUSC.G026.gz",
    "lusc.meta.gz": "data_sources/tcga/metadata/SC/LUSC/tcga.tcga.LUSC.MD.gz",
    "uppsala.counts.gz": "data_sources/sra/gene_sums/49/SRP074349/sra.gene_sums.SRP074349.G026.gz",
    "uppsala.meta.gz": "data_sources/sra/metadata/49/SRP074349/sra.sra.SRP074349.MD.gz",
}
# Codes are defined in the study's own description on SRA. Code 3 (large cell / not
# otherwise specified) is neither class, so those tumours are left out.
UPPSALA_HISTOLOGY = {"1": "LUSC", "2": "LUAD"}


def download(raw_dir: Path) -> None:
    """Fetch about 180 MB. Files that already exist are kept."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, path in FILES.items():
        target = raw_dir / name
        if target.exists():
            continue
        log.info("Downloading %s", name)
        # Write to a temporary name so an interrupted download is never mistaken for a full one.
        partial = target.with_suffix(".part")
        with urllib.request.urlopen(f"{BASE_URL}/{path}", timeout=60) as response:
            with open(partial, "wb") as handle:
                shutil.copyfileobj(response, handle)
        partial.rename(target)


def protein_coding_genes(gtf: Path) -> pd.Series:
    """Map Ensembl gene id to gene symbol for protein-coding genes."""
    table = pd.read_csv(gtf, sep="\t", comment="#", header=None, usecols=[2, 8])
    attributes = table.loc[table[2] == "gene", 8]
    genes = attributes.str.extract(
        r'gene_id "(?P<id>[^"]+)".*?gene_type "(?P<type>[^"]+)".*?gene_name "(?P<symbol>[^"]+)"'
    )
    return genes[genes["type"] == "protein_coding"].set_index("id")["symbol"]


def _read_counts(path: Path, symbols: pd.Series) -> pd.DataFrame:
    """Return samples x gene symbols, summing the few symbols that map to several ids."""
    counts = pd.read_csv(path, sep="\t", comment="#", index_col=0)
    counts = counts.loc[counts.index.intersection(symbols.index)]
    return counts.groupby(symbols.loc[counts.index].to_numpy()).sum().T


def _tcga_cohort(raw_dir: Path, project: str, symbols: pd.Series) -> pd.DataFrame:
    meta = pd.read_csv(raw_dir / f"{project}.meta.gz", sep="\t", low_memory=False)
    meta = meta[meta["cgc_sample_sample_type"] == "Primary Tumor"]
    # Some patients were sequenced more than once. Keeping one sample per patient means
    # the same person can never sit in both the training and the validation fold.
    meta = meta.sort_values("tcga_barcode").drop_duplicates("gdc_cases.submitter_id")
    counts = _read_counts(raw_dir / f"{project}.counts.gz", symbols)
    counts = counts.loc[meta["external_id"]]
    counts.index = meta["gdc_cases.submitter_id"].to_numpy()
    return counts


def build_tcga(raw_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    symbols = protein_coding_genes(raw_dir / "genes.gtf.gz")
    parts = {name.upper(): _tcga_cohort(raw_dir, name, symbols) for name in ("luad", "lusc")}
    labels = pd.concat([pd.Series(name, index=part.index) for name, part in parts.items()])
    return pd.concat(parts.values()), labels.rename("group")


def parse_attributes(text: str) -> dict[str, str]:
    """Parse SRA's 'key;;value|key;;value' sample attributes."""
    return dict(item.split(";;", 1) for item in str(text).split("|") if ";;" in item)


def build_uppsala(raw_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    symbols = protein_coding_genes(raw_dir / "genes.gtf.gz")
    meta = pd.read_csv(raw_dir / "uppsala.meta.gz", sep="\t", low_memory=False)
    histology = meta["sample_attributes"].map(lambda text: parse_attributes(text).get("histology"))
    meta["group"] = histology.map(UPPSALA_HISTOLOGY)
    counts = _read_counts(raw_dir / "uppsala.counts.gz", symbols)
    # One tumour was often sequenced in several runs. Those are technical repeats: add them up.
    counts = counts.loc[meta["external_id"]].groupby(meta["sample_title"].to_numpy()).sum()
    labels = meta.drop_duplicates("sample_title").set_index("sample_title")["group"].dropna()
    return counts.loc[labels.index], labels


def prepare(data_dir: Path) -> None:
    """Download everything and cache both cohorts for fast reuse."""
    raw_dir = data_dir / "raw"
    download(raw_dir)
    for name, build in (("tcga", build_tcga), ("uppsala", build_uppsala)):
        counts, labels = build(raw_dir)
        counts.to_pickle(data_dir / f"{name}.pkl")
        labels.to_csv(data_dir / f"{name}_labels.csv", index_label="sample")
        log.info("%s: %d samples, %d genes, %s", name, *counts.shape, dict(labels.value_counts()))


def load(data_dir: Path, name: str) -> tuple[pd.DataFrame, pd.Series]:
    path = data_dir / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `bioinsight download` first.")
    labels = pd.read_csv(data_dir / f"{name}_labels.csv", index_col="sample")["group"]
    return pd.read_pickle(path), labels
