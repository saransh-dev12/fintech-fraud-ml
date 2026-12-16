"""FastAPI scoring service for the calibrated fraud model."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_MODEL_PATH = "models/model.joblib"


def _sanitize_json(value: Any) -> Any:
    """Replace non-finite floats so validation error responses stay valid JSON."""
    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return str(value)
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


class Transaction(BaseModel):
    """A single transaction. Feature names match the training data (V1..V28, Amount)."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    transaction_id: str | None = Field(default=None, max_length=128)
    v1: float = Field(alias="V1", allow_inf_nan=False)
    v2: float = Field(alias="V2", allow_inf_nan=False)
    v3: float = Field(alias="V3", allow_inf_nan=False)
    v4: float = Field(alias="V4", allow_inf_nan=False)
    v5: float = Field(alias="V5", allow_inf_nan=False)
    v6: float = Field(alias="V6", allow_inf_nan=False)
    v7: float = Field(alias="V7", allow_inf_nan=False)
    v8: float = Field(alias="V8", allow_inf_nan=False)
    v9: float = Field(alias="V9", allow_inf_nan=False)
    v10: float = Field(alias="V10", allow_inf_nan=False)
    v11: float = Field(alias="V11", allow_inf_nan=False)
    v12: float = Field(alias="V12", allow_inf_nan=False)
    v13: float = Field(alias="V13", allow_inf_nan=False)
    v14: float = Field(alias="V14", allow_inf_nan=False)
    v15: float = Field(alias="V15", allow_inf_nan=False)
    v16: float = Field(alias="V16", allow_inf_nan=False)
    v17: float = Field(alias="V17", allow_inf_nan=False)
    v18: float = Field(alias="V18", allow_inf_nan=False)
    v19: float = Field(alias="V19", allow_inf_nan=False)
    v20: float = Field(alias="V20", allow_inf_nan=False)
    v21: float = Field(alias="V21", allow_inf_nan=False)
    v22: float = Field(alias="V22", allow_inf_nan=False)
    v23: float = Field(alias="V23", allow_inf_nan=False)
    v24: float = Field(alias="V24", allow_inf_nan=False)
    v25: float = Field(alias="V25", allow_inf_nan=False)
    v26: float = Field(alias="V26", allow_inf_nan=False)
    v27: float = Field(alias="V27", allow_inf_nan=False)
    v28: float = Field(alias="V28", allow_inf_nan=False)
    amount: float = Field(alias="Amount", ge=0.0, allow_inf_nan=False)


class ScoreRequest(Transaction):
    """Single scoring request (same schema as Transaction)."""


class ScoreResponse(BaseModel):
    transaction_id: str | None
    fraud_probability: float = Field(ge=0.0, le=1.0)
    threshold: float
    flagged: bool
    model_name: str
    model_version: str


class BatchScoreRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=1000)


class BatchScoreResponse(BaseModel):
    count: int
    predictions: list[ScoreResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
    threshold: float | None = None
    feature_count: int | None = None


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    calibration_method: str
    threshold: float
    seed: int
    feature_names: list[str]
    cost_config: dict[str, Any]


def _load_bundle(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if not p.exists():
        return None
    bundle = joblib.load(p)
    required = {"model", "threshold", "feature_names", "model_name", "model_version"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError(f"Invalid model bundle at {p}")
    return bundle


def _features_frame(transactions: list[Transaction], feature_names: list[str]) -> pd.DataFrame:
    rows = []
    for tx in transactions:
        row = {}
        for name in feature_names:
            attr = name.lower()
            if not hasattr(tx, attr):
                raise HTTPException(
                    status_code=500, detail=f"Model expects unknown feature {name!r}"
                )
            row[name] = float(getattr(tx, attr))
        rows.append(row)
    return pd.DataFrame(rows, columns=feature_names)


def _predict(
    transactions: list[Transaction], bundle: dict[str, Any]
) -> list[ScoreResponse]:
    frame = _features_frame(transactions, list(bundle["feature_names"]))
    probs = np.asarray(bundle["model"].predict_proba(frame))[:, 1]
    threshold = float(bundle["threshold"])
    responses: list[ScoreResponse] = []
    for tx, prob in zip(transactions, probs, strict=True):
        p = float(min(max(float(prob), 0.0), 1.0))
        responses.append(
            ScoreResponse(
                transaction_id=tx.transaction_id,
                fraud_probability=p,
                threshold=threshold,
                flagged=bool(p >= threshold),
                model_name=str(bundle["model_name"]),
                model_version=str(bundle["model_version"]),
            )
        )
    return responses


def create_app(model_path: str | Path | None = None) -> FastAPI:
    """Application factory. Model is loaded lazily from `model_path` or env var."""
    resolved = Path(
        model_path
        if model_path is not None
        else os.environ.get("FRAUD_MODEL_PATH", DEFAULT_MODEL_PATH)
    )
    app = FastAPI(
        title="fintech-fraud-ml scoring API",
        version="0.1.0",
        description="Calibrated fraud probability scoring with a cost-based threshold.",
    )
    app.state.model_path = resolved
    app.state.bundle = None
    app.state.load_error = None

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": _sanitize_json(exc.errors())},
        )

    def get_bundle() -> dict[str, Any] | None:
        if app.state.bundle is not None:
            return app.state.bundle
        try:
            bundle = _load_bundle(app.state.model_path)
        except Exception as exc:  # pragma: no cover - defensive
            app.state.load_error = str(exc)
            return None
        if bundle is not None:
            app.state.bundle = bundle
        return bundle

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        bundle = get_bundle()
        if bundle is None:
            return HealthResponse(
                status="degraded",
                model_loaded=False,
            )
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=str(bundle["model_name"]),
            model_version=str(bundle["model_version"]),
            threshold=float(bundle["threshold"]),
            feature_count=len(bundle["feature_names"]),
        )

    @app.get("/model", response_model=ModelInfoResponse)
    def model_info() -> ModelInfoResponse:
        bundle = get_bundle()
        if bundle is None:
            raise HTTPException(
                status_code=503,
                detail=f"Model not loaded from {app.state.model_path}. Run `make train`.",
            )
        return ModelInfoResponse(
            model_name=str(bundle["model_name"]),
            model_version=str(bundle["model_version"]),
            calibration_method=str(bundle.get("calibration_method", "unknown")),
            threshold=float(bundle["threshold"]),
            seed=int(bundle.get("seed", -1)),
            feature_names=list(bundle["feature_names"]),
            cost_config=dict(bundle.get("cost_config", {})),
        )

    @app.post("/score", response_model=ScoreResponse)
    def score(request: ScoreRequest) -> ScoreResponse:
        bundle = get_bundle()
        if bundle is None:
            raise HTTPException(
                status_code=503,
                detail=f"Model not loaded from {app.state.model_path}. Run `make train`.",
            )
        return _predict([request], bundle)[0]

    @app.post("/score/batch", response_model=BatchScoreResponse)
    def score_batch(request: BatchScoreRequest) -> BatchScoreResponse:
        bundle = get_bundle()
        if bundle is None:
            raise HTTPException(
                status_code=503,
                detail=f"Model not loaded from {app.state.model_path}. Run `make train`.",
            )
        preds = _predict(request.transactions, bundle)
        return BatchScoreResponse(count=len(preds), predictions=preds)

    return app


app = create_app()
