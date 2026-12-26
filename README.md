# BioInsight

[![CI](https://github.com/PavanPancholi/bioinsight/actions/workflows/ci.yml/badge.svg)](https://github.com/PavanPancholi/bioinsight/actions/workflows/ci.yml)

BioInsight takes a gene expression dataset from raw numbers to tested conclusions: quality
control, normalisation, PCA, clustering, differential expression and machine learning. It
has a dashboard, a REST API and a command line.

It also ships with a trained model that tells two lung cancer subtypes apart. The model
learned from 1,017 American tumours (TCGA) and was then tested on 175 tumours from a hospital
in Sweden.

![Model results](docs/images/results.png)

> For research and education only. Not for clinical diagnosis.

## Results

The task is to tell lung adenocarcinoma (LUAD) from lung squamous cell carcinoma (LUSC).

| Model | ROC-AUC, TCGA cross-validation | ROC-AUC, Uppsala (95% interval) | F1, Uppsala |
|---|---|---|---|
| Majority class | 0.500 | 0.500 | 0.000 |
| Four known marker genes | 0.979 ± 0.006 | 0.980 (0.954 to 0.999) | 0.970 |
| **Logistic regression, L1 (chosen)** | **0.991 ± 0.003** | **0.986 (0.970 to 1.000)** | **0.955** |
| Logistic regression, L2 | 0.987 ± 0.006 | 0.989 (0.973 to 1.000) | 0.977 |
| Random forest | 0.986 ± 0.004 | 0.986 (0.965 to 1.000) | 0.977 |
| Gradient boosting | 0.992 ± 0.003 | 0.989 (0.972 to 1.000) | 0.977 |
| Neural network (PyTorch) | 0.986 ± 0.006 | 0.986 (0.965 to 1.000) | 0.977 |

What these numbers say:

- **The models generalise.** Scores barely change on patients from another country and laboratory.
- **Complex models did not win.** On the Uppsala cohort the intervals of all trained models
  overlap. The chosen model uses only 46 genes and is easy to explain.
- **Known biology is a strong baseline.** Four genes that pathologists already stain for
  (TP63, KRT5, NKX2-1, NAPSA) do about as well on the Uppsala cohort. The chosen model found
  KRT5 by itself as its strongest gene.

All numbers come from [`results/metrics.json`](results/metrics.json), which `bioinsight train` writes.

## Quick start

With Docker, which starts the dashboard, the API and PostgreSQL:

```bash
git clone https://github.com/PavanPancholi/bioinsight.git
cd bioinsight
docker compose up --build
```

- Dashboard: http://localhost:8501
- API documentation: http://localhost:8000/docs

With Python 3.11 or newer:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[deep,dashboard,dev]"
streamlit run dashboard/app.py               # dashboard
uvicorn bioinsight.api.app:app               # API, using SQLite
```

## Use it on your own data

You need two files: an expression matrix (genes in rows, samples in columns) and a label file
(`sample,group`). CSV and TSV work, gzipped or not. Try the bundled mouse dataset:

```bash
bioinsight analyse examples/mouse_diet_expression.csv.gz examples/mouse_diet_labels.csv \
  --group High-fat --reference Normal --output report.html
```

The same through the API:

```bash
curl -F expression=@examples/mouse_diet_expression.csv.gz \
     -F labels=@examples/mouse_diet_labels.csv http://localhost:8000/analyses
curl -F expression=@examples/lung_expression.csv.gz http://localhost:8000/predictions
```

| Endpoint | Purpose |
|---|---|
| `POST /analyses` | Analyse a labelled dataset |
| `GET /analyses/{id}/report` | Download the report as one HTML file |
| `POST /predictions` | Predict LUAD or LUSC from raw counts |
| `GET /model` | Training data and test scores of the shipped model |
| `GET /experiments` | Every recorded training run |

![Heatmap of the top genes](docs/images/heatmap.png)

## Reproduce the model

```bash
bioinsight download   # about 180 MB from the public recount3 bucket
bioinsight train      # about 7 minutes on 4 cores
```

Each run is recorded in the database with a hash of the data, the code version, the settings
and every score.

## How it works

```mermaid
flowchart LR
    files[Expression matrix + labels] --> io[data/io.py<br/>validate]
    recount[(recount3)] --> build[data/recount.py<br/>build cohorts]
    io --> analysis[analysis.py<br/>QC, PCA, clusters, genes, models]
    build --> lung[lung.py<br/>compare, choose, test]
    lung --> model[(models/ and results/)]
    lung --> db[(PostgreSQL)]
    analysis --> dashboard[Streamlit dashboard]
    analysis --> api[FastAPI]
    analysis --> report[HTML report]
    model --> dashboard
    model --> api
    api <--> db
```

[docs/design.md](docs/design.md) explains the main choices and their limits.

## Tests

```bash
pytest
ruff check .
```

The tests use synthetic data with planted signal genes, so they check that the right answer
comes out. One test shuffles the labels and confirms that the score falls to chance, which
would fail if information leaked from the test folds. CI also starts the containers and runs
an analysis against PostgreSQL.

## From the earlier pipeline

BioInsight grew out of my
[Gene-Expression-Pipeline](https://github.com/PavanPancholi/Gene-Expression-Pipeline), a script
for one mouse dataset (GDS6000, brown fat on a normal or high-fat diet). That dataset is now an
example here. Correcting for multiple testing changes the answer: in this pipeline 63 genes pass
the script's thresholds (p < 0.05 and a log2 fold change above 0.5), but only 32 remain when the
false discovery rate is held below 5% instead.

## Data sources

- TCGA LUAD and LUSC, and SRP074349 / [GSE81089](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81089),
  all processed uniformly by [recount3](https://rna.recount.bio/).
- [GDS6000](https://www.ncbi.nlm.nih.gov/sites/GDSbrowser?acc=GDS6000) from NCBI GEO.
