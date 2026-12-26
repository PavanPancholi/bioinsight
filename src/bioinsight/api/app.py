"""REST API. Interactive documentation is served at /docs."""

import io
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from bioinsight import __version__, config, tracking
from bioinsight.analysis import analyse
from bioinsight.data.io import DataError, read_expression, read_labels
from bioinsight.predict import Predictor
from bioinsight.report import render_report

log = logging.getLogger("bioinsight.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    app.state.sessions = tracking.make_session_factory(config.DATABASE_URL)
    try:
        app.state.predictor = Predictor.load(config.MODEL_DIR)
    except FileNotFoundError:
        log.warning("No trained model in %s. /predictions will return 503.", config.MODEL_DIR)
        app.state.predictor = None
    yield


app = FastAPI(
    title="BioInsight", version=__version__, lifespan=lifespan,
    description="Gene expression analysis and lung cancer subtype prediction. "
                "For research and education only, not for clinical diagnosis.",
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    log.info("%s %s %d %.0fms", request.method, request.url.path, response.status_code,
             1000 * (time.perf_counter() - start))
    return response


@app.exception_handler(DataError)
async def data_error(request: Request, error: DataError):
    return JSONResponse(status_code=422, content={"detail": str(error)})


def get_session(request: Request):
    with request.app.state.sessions() as session:
        yield session


def get_predictor(request: Request) -> Predictor:
    if request.app.state.predictor is None:
        raise HTTPException(503, "No trained model is available. Run `bioinsight train` first.")
    return request.app.state.predictor


def read_upload(upload: UploadFile) -> io.BytesIO:
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    content = upload.file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, f"Files may be at most {config.MAX_UPLOAD_MB} MB.")
    return io.BytesIO(content)


SessionDep = Annotated[Session, Depends(get_session)]
PredictorDep = Annotated[Predictor, Depends(get_predictor)]


class AnalysisOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    created_at: datetime
    summary: dict


class ScoreOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    model: str
    evaluation: str
    metric: str
    value: float
    spread: float | None


class ExperimentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    created_at: datetime
    data_fingerprint: str
    code_version: str
    settings: dict
    scores: list[ScoreOut]


@app.get("/health", tags=["service"])
def health(session: SessionDep, request: Request) -> dict:
    session.execute(text("SELECT 1"))
    return {"status": "ok", "model_loaded": request.app.state.predictor is not None}


@app.get("/model", tags=["prediction"])
def model_card(predictor: PredictorDep) -> dict:
    """What the model was trained on and how it scored on the independent cohort."""
    return predictor.card


# Endpoints below are plain `def`, so FastAPI runs them in a worker thread and a long
# analysis does not block other requests.
@app.post("/predictions", tags=["prediction"])
def predict(predictor: PredictorDep, expression: UploadFile = File()) -> list[dict]:
    """Predict LUAD or LUSC for each sample in a raw count matrix (genes in rows)."""
    counts: pd.DataFrame = read_expression(read_upload(expression), expression.filename)
    return predictor.predict(counts).to_dict("records")


@app.post("/analyses", status_code=201, tags=["analysis"])
def create_analysis(
    session: SessionDep,
    expression: UploadFile = File(description="Genes in rows, samples in columns"),
    labels: UploadFile = File(description="Two columns: sample, group"),
    group: str | None = Form(None),
    reference: str | None = Form(None),
    with_models: bool = Form(True),
) -> AnalysisOut:
    """Run QC, PCA, clustering, differential expression and model comparison."""
    result = analyse(
        read_expression(read_upload(expression), expression.filename),
        read_labels(read_upload(labels), labels.filename),
        group, reference, name=(expression.filename or "upload")[:200], with_models=with_models,
    )
    record = tracking.Analysis(name=result.name, summary=result.summary(),
                               report_html=render_report(result))
    session.add(record)
    session.commit()
    return AnalysisOut.model_validate(record)


@app.get("/analyses", tags=["analysis"])
def list_analyses(session: SessionDep, limit: int = Query(20, ge=1, le=100)) -> list[AnalysisOut]:
    rows = session.scalars(select(tracking.Analysis).order_by(tracking.Analysis.id.desc())
                           .limit(limit))
    return [AnalysisOut.model_validate(row) for row in rows]


def _find(session: Session, analysis_id: int) -> tracking.Analysis:
    record = session.get(tracking.Analysis, analysis_id)
    if record is None:
        raise HTTPException(404, "No analysis with this id.")
    return record


@app.get("/analyses/{analysis_id}", tags=["analysis"])
def get_analysis(analysis_id: int, session: SessionDep) -> AnalysisOut:
    return AnalysisOut.model_validate(_find(session, analysis_id))


@app.get("/analyses/{analysis_id}/report", response_class=HTMLResponse, tags=["analysis"])
def get_report(analysis_id: int, session: SessionDep) -> HTMLResponse:
    """Download the analysis as one HTML file with interactive charts."""
    record = _find(session, analysis_id)
    headers = {"Content-Disposition": f'attachment; filename="bioinsight-{record.id}.html"'}
    return HTMLResponse(record.report_html, headers=headers)


@app.get("/experiments", tags=["experiments"])
def get_experiments(session: SessionDep,
                    limit: int = Query(20, ge=1, le=100)) -> list[ExperimentOut]:
    """Every recorded training run with its data hash, code version, settings and scores."""
    return [ExperimentOut.model_validate(e) for e in tracking.list_experiments(session, limit)]
