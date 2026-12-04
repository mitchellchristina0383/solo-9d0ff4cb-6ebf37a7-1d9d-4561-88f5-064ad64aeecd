"""FastAPI surface for the asynchronous bounded-staleness SGD trainer."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from .engine import DriftVersionOutOfRange, TrainingEngine


# ------------------------------------------------------------------ configuration


def _drift_window_size_from_env() -> int:
    """Configurable N: number of most recent successful updates whose
    versions remain queryable by the drift endpoint."""

    raw = os.environ.get("DRIFT_WINDOW_SIZE")
    if raw is None or raw.strip() == "":
        return 20
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(
            f"DRIFT_WINDOW_SIZE must be a positive integer, got {raw!r}"
        ) from exc
    if value < 1:
        raise RuntimeError(
            f"DRIFT_WINDOW_SIZE must be a positive integer, got {value}"
        )
    return value


# --------------------------------------------------------------------- schemas


class Sample(BaseModel):
    x: float = Field(description="Measured value (probe reading)")
    y: float = Field(description="Reference value (ground truth)")


class BatchSubmit(BaseModel):
    batch_id: str = Field(
        min_length=1,
        max_length=128,
        description="Client-supplied lot/batch identifier; re-posting it is an idempotent retry",
    )
    samples: list[Sample] = Field(min_length=1)
    station_id: int | None = Field(
        default=None, description="Pin the batch to a station; omit to auto-balance"
    )

    @field_validator("batch_id")
    @classmethod
    def _strip_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("batch_id must not be blank")
        return value

    @field_validator("samples")
    @classmethod
    def _finite_samples(cls, values: list[Sample]) -> list[Sample]:
        for sample in values:
            if not (np.isfinite(sample.x) and np.isfinite(sample.y)):
                raise ValueError("sample values must be finite")
        return values


class StationPatch(BaseModel):
    learning_rate: float | None = Field(default=None, gt=0.0, le=10.0)
    latency_ms: float | None = Field(default=None, ge=0.0, le=3600_000.0)
    max_staleness: int | None = Field(default=None, ge=0, le=1_000_000)
    max_recomputes: int | None = Field(default=None, ge=0, le=1_000_000)


class ModelOut(BaseModel):
    weights: dict[str, float]
    version: int
    updates: int
    total_recomputes: int
    last_update_at: Any = None
    last_batch_id: str | None = None


class BatchOut(BaseModel):
    batch_id: str
    station_id: int
    status: str
    sample_count: int
    attempts: int
    recomputes: int
    committed_version: int | None
    staleness_at_commit: int | None
    forced_commit: bool
    loss: float | None
    gradient_norm: float | None
    error: str | None
    submitted_at: Any = None
    started_at: Any = None
    finished_at: Any = None


class StationOut(BaseModel):
    station_id: int
    learning_rate: float
    latency_ms: float
    max_staleness: int
    max_recomputes: int
    busy: bool
    current_batch_id: str | None
    queue_depth: int
    batches_processed: int
    batches_committed: int
    recomputes: int


class SubmitResult(BaseModel):
    duplicate: bool = Field(
        description="True when batch_id already existed; no second enqueue/update happened"
    )
    batch: BatchOut


class DriftBatchImpact(BaseModel):
    batch_id: str
    committed_version: int
    station_id: int | None
    change: float = Field(
        description="Conversion value after the batch entered the model minus "
        "the value just before it; computed from the weights actually in "
        "effect, so a stale-gradient batch is still measured by its real "
        "before/after difference."
    )


class DriftWindowInfo(BaseModel):
    window_size: int = Field(description="Configured N (recent successful updates)")
    window_start_version: int
    window_end_version: int


class DriftReport(BaseModel):
    measured_x: float
    start_version: int
    end_version: int
    start_value: float = Field(
        description="Conversion value of the measured reading under the start-version weights"
    )
    end_value: float = Field(
        description="Conversion value of the measured reading under the end-version weights"
    )
    net_change: float = Field(description="end_value - start_value")
    has_net_drift: bool = Field(
        description="False when net_change is zero: the positive and negative "
        "influences cancelled out and there is no net drift."
    )
    top_batches: list[DriftBatchImpact] = Field(
        description="At most three batches whose change points the same way as "
        "the net change, largest magnitude first; equal magnitudes keep "
        "commit (entry-to-model) order. Empty when there is no net drift."
    )
    window: DriftWindowInfo


# --------------------------------------------------------------------- app


def create_app(
    engine: TrainingEngine | None = None,
    *,
    drift_window_size: int | None = None,
) -> FastAPI:
    if engine is None:
        engine = TrainingEngine(
            drift_window_size=(
                drift_window_size
                if drift_window_size is not None
                else _drift_window_size_from_env()
            )
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine
        await app.state.engine.start()
        try:
            yield
        finally:
            await app.state.engine.stop()

    app = FastAPI(
        title="Probe Calibration Async SGD API",
        version="1.0.0",
        description=(
            "Asynchronous bounded-staleness SGD over two local training stations "
            "with simulated per-station compute latency. Batches carry a lot id, "
            "are idempotent on retry, and expose weights, version, progress and "
            "recompute counts."
        ),
        lifespan=lifespan,
    )

    def eng() -> TrainingEngine:
        return app.state.engine

    def station_or_404(station_id: int) -> None:
        if station_id not in eng().stations:
            raise HTTPException(
                status_code=404, detail=f"unknown station {station_id}"
            )

    @app.post("/batches", response_model=SubmitResult, status_code=202)
    async def submit_batch(payload: BatchSubmit) -> SubmitResult:
        """Accept a lot of samples; idempotent on ``batch_id``."""

        if payload.station_id is not None:
            station_or_404(payload.station_id)
        samples = np.array(
            [[s.x, s.y] for s in payload.samples], dtype=np.float64
        )
        record, duplicate = await eng().submit_batch(
            payload.batch_id, samples, payload.station_id
        )
        return SubmitResult(
            duplicate=duplicate, batch=BatchOut(**eng().batch_view(record))
        )

    @app.get("/batches/{batch_id}", response_model=BatchOut)
    async def get_batch(batch_id: str) -> BatchOut:
        record = eng().get_batch(batch_id)
        if record is None:
            raise HTTPException(status_code=404, detail="unknown batch")
        return BatchOut(**eng().batch_view(record))

    @app.get("/batches", response_model=list[BatchOut])
    async def list_batches(limit: int = Query(default=50, ge=1, le=500)) -> list[BatchOut]:
        return [BatchOut(**eng().batch_view(r)) for r in eng().recent_batches(limit)]

    @app.get("/model", response_model=ModelOut)
    async def get_model() -> ModelOut:
        return ModelOut(**eng().model_view())

    @app.get("/stations", response_model=list[StationOut])
    async def list_stations() -> list[StationOut]:
        return [
            StationOut(**eng().station_view(sid))
            for sid in sorted(eng().stations)
        ]

    @app.get("/stations/{station_id}", response_model=StationOut)
    async def get_station(station_id: int) -> StationOut:
        station_or_404(station_id)
        return StationOut(**eng().station_view(station_id))

    @app.patch("/stations/{station_id}", response_model=StationOut)
    async def patch_station(station_id: int, patch: StationPatch) -> StationOut:
        """Tune learning rate, simulated latency and staleness/recompute limits.

        Changes apply to the next attempt a station starts; an in-flight
        computation finishes with the parameters it snapshotted.
        """

        station_or_404(station_id)
        eng().update_station(station_id, patch.model_dump(exclude_unset=True))
        return StationOut(**eng().station_view(station_id))

    @app.get("/drift/attribution", response_model=DriftReport)
    async def drift_attribution(
        measured_x: float = Query(
            description="Measured probe reading whose converted value is compared"
        ),
        start_version: int = Query(
            ge=0, description="Window start model version (inclusive)"
        ),
        end_version: int = Query(
            ge=0, description="Window end model version (inclusive)"
        ),
    ) -> DriftReport:
        """Attribute conversion-value drift to the batches committed between
        two model versions.

        The queryable range is the window formed by the N most recent
        successful updates, including the anchor version at the window start.
        The window is snapshotted when the query begins, so batches the two
        stations commit while this request is handled do not move it.
        """

        if not np.isfinite(measured_x):
            raise HTTPException(
                status_code=422, detail="measured_x must be a finite number"
            )
        if start_version > end_version:
            window_start, window_end = eng().drift_query_range()
            raise HTTPException(
                status_code=422,
                detail={
                    "message": (
                        "start_version must not be greater than end_version; "
                        f"queryable range is versions {window_start}..{window_end}"
                    ),
                    "window_start_version": window_start,
                    "window_end_version": window_end,
                },
            )
        try:
            report = eng().drift_report(
                float(measured_x), start_version, end_version
            )
        except DriftVersionOutOfRange as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": (
                        f"{exc.args[0]}; only versions produced by the last "
                        f"{eng().drift_window_size} successful updates can be "
                        "queried (the window start is included)"
                    ),
                    "requested_start_version": exc.requested_start,
                    "requested_end_version": exc.requested_end,
                    "window_start_version": exc.window_start,
                    "window_end_version": exc.window_end,
                },
            ) from exc
        return DriftReport(**report)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
