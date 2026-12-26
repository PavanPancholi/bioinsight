"""Experiment tracking in a SQL database (PostgreSQL in Docker, SQLite otherwise)."""

import hashlib
import subprocess
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    String,
    Text,
    TypeDecorator,
    create_engine,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    selectinload,
    sessionmaker,
)


class Base(DeclarativeBase):
    pass


class UTCDateTime(TypeDecorator):
    """SQLite drops the time zone, PostgreSQL keeps it. This makes both return UTC."""

    impl = DateTime(timezone=True)
    cache_ok = True

    def process_result_value(self, value, dialect):
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value


def _now() -> datetime:
    return datetime.now(UTC)


class Experiment(Base):
    """One training run: which data, which settings, which code."""

    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), index=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_now)
    data_fingerprint: Mapped[str] = mapped_column(String(64))
    code_version: Mapped[str] = mapped_column(String(64))
    settings: Mapped[dict] = mapped_column(JSON)
    scores: Mapped[list["ModelScore"]] = relationship(
        back_populates="experiment", cascade="all, delete-orphan", order_by="ModelScore.id"
    )


class ModelScore(Base):
    """One metric of one model on one evaluation set. The long format allows new metrics."""

    __tablename__ = "model_scores"

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_id: Mapped[int] = mapped_column(ForeignKey("experiments.id"), index=True)
    model: Mapped[str] = mapped_column(String(100))
    evaluation: Mapped[str] = mapped_column(String(50))  # "cross_validation" or "external"
    metric: Mapped[str] = mapped_column(String(50))
    value: Mapped[float] = mapped_column(Float)
    spread: Mapped[float | None] = mapped_column(Float)  # standard deviation across folds
    experiment: Mapped[Experiment] = relationship(back_populates="scores")


class Analysis(Base):
    """One uploaded dataset that was analysed through the API."""

    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=_now)
    summary: Mapped[dict] = mapped_column(JSON)
    report_html: Mapped[str] = mapped_column(Text)


def make_session_factory(url: str) -> sessionmaker[Session]:
    engine = create_engine(url, pool_pre_ping=True)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)


def fingerprint(matrix: pd.DataFrame, labels: pd.Series) -> str:
    """A hash of the exact values, samples and labels, so a result names its input."""
    digest = hashlib.sha256()
    for part in (matrix, labels):
        digest.update(pd.util.hash_pandas_object(part, index=True).to_numpy().tobytes())
    digest.update("\n".join(map(str, matrix.columns)).encode())
    return digest.hexdigest()


def code_version() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return f"{commit}-modified" if dirty else commit
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def record_experiment(session: Session, name: str, data_fingerprint: str, settings: dict,
                      scores: list[dict]) -> Experiment:
    experiment = Experiment(name=name, data_fingerprint=data_fingerprint,
                            code_version=code_version(), settings=settings,
                            scores=[ModelScore(**row) for row in scores])
    session.add(experiment)
    session.commit()
    return experiment


def list_experiments(session: Session, limit: int = 50) -> list[Experiment]:
    query = (select(Experiment).options(selectinload(Experiment.scores))
             .order_by(Experiment.id.desc()).limit(limit))
    return list(session.scalars(query))
