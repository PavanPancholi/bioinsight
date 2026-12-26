"""Integration tests: real HTTP requests through file parsing, analysis and the database."""

import gzip
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from bioinsight import config
from bioinsight.api.app import app

ROOT = Path(__file__).parents[1]
LUNG = ROOT / "examples" / "lung_expression.csv.gz"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATABASE_URL", f"sqlite:///{tmp_path}/test.db")
    monkeypatch.setattr(config, "MODEL_DIR", ROOT / "models")
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def files(dataset):
    counts, labels = dataset
    return {"expression": ("counts.csv", counts.T.to_csv(index_label="gene")),
            "labels": ("labels.csv", labels.to_csv(index_label="sample"))}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_analysis_is_stored_and_reported(client, files):
    response = client.post("/analyses", files=files, data={"group": "case"})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["summary"]["genes_higher"] == 10
    assert body["summary"]["comparison"] == "case vs control"
    assert len(body["summary"]["models"]) == 4
    assert client.get(f"/analyses/{body['id']}").json() == body
    assert client.get("/analyses").json() == [body]
    report = client.get(f"/analyses/{body['id']}/report")
    assert "SIGNAL0" in report.text and "attachment" in report.headers["content-disposition"]


def test_report_escapes_names_from_the_file(client, files):
    name, labels = files["labels"]
    files["labels"] = (name, labels.replace("case", "<script>alert(1)</script>"))
    body = client.post("/analyses", files=files, data={"with_models": "false"}).json()
    assert "<script>alert(1)" not in client.get(f"/analyses/{body['id']}/report").text


def test_user_mistakes_give_422(client, files):
    wrong_group = client.post("/analyses", files=files, data={"group": "nobody"})
    assert wrong_group.status_code == 422 and "nobody" in wrong_group.json()["detail"]
    too_small = client.post("/predictions", files={"expression": files["expression"]})
    assert too_small.status_code == 422 and "transcriptome" in too_small.json()["detail"]


def test_missing_analysis_is_404(client):
    assert client.get("/analyses/99").status_code == 404
    assert client.get("/analyses/99/report").status_code == 404


def test_upload_limit(client, files, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    assert client.post("/analyses", files=files).status_code == 413


def test_missing_model_is_503(client, tmp_path, monkeypatch, files):
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path)
    with TestClient(app) as without_model:
        response = without_model.post("/predictions", files={"expression": files["expression"]})
    assert response.status_code == 503


def test_shipped_model_predicts_real_tumours(client):
    """Guards the saved model: it must load and still separate real samples."""
    response = client.post("/predictions", files={"expression": (LUNG.name, LUNG.read_bytes())})
    assert response.status_code == 200, response.text
    predicted = pd.DataFrame(response.json()).set_index("sample")["prediction"]
    labels = pd.read_csv(ROOT / "examples" / "lung_labels.csv", index_col=0)["group"]
    assert (predicted == labels).mean() > 0.9


def test_log_values_are_rejected_for_prediction(client):
    counts = pd.read_csv(LUNG, index_col=0)
    small = (counts.rank() / len(counts)).round(3)
    content = gzip.compress(small.to_csv().encode())
    response = client.post("/predictions", files={"expression": ("log.csv.gz", content)})
    assert response.status_code == 422 and "raw counts" in response.json()["detail"]
