"""HTTP service: upload a LAS file, get the lithology at every depth."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from tabaqa import __version__
from tabaqa.data import CODES, NAMES
from tabaqa.las import LasError, read_las, write_las
from tabaqa.predictor import COLOURS, MODELS, Predictor, intervals

MAX_BYTES = 60 * 1024 * 1024
LOG_CURVES = ("GR", "RHOB", "NPHI", "DTC", "PEF", "RDEP", "RMED", "CALI")


def create_app(predictor: Predictor, cors: list[str] | None = None) -> FastAPI:
    app = FastAPI(title="Tabaqa", version=__version__)
    if cors:
        app.add_middleware(CORSMiddleware, allow_origins=cors, allow_methods=["*"], allow_headers=["*"])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "models": list(MODELS)}

    @app.get("/classes")
    def classes() -> list[dict]:
        rows = enumerate(zip(CODES, NAMES, COLOURS, strict=True))
        return [{"index": i, "code": c, "name": n, "colour": k} for i, (c, n, k) in rows]

    @app.post("/predict", response_model=None)
    async def predict(
        file: Annotated[UploadFile, File(description="LAS 2.0 file")],
        model: Annotated[str, Query(pattern="^(ensemble|sequence|boosting)$")] = "ensemble",
        output: Annotated[str, Query(pattern="^(json|csv|las)$")] = "json",
        curves: bool = True,
        probabilities: bool = False,
    ):
        content = await file.read(MAX_BYTES + 1)
        if len(content) > MAX_BYTES:
            raise HTTPException(413, f"files up to {MAX_BYTES // (1024 * 1024)} MB")
        try:
            log = read_las(content)
        except LasError as error:
            raise HTTPException(422, str(error)) from error

        predictions = predictor.predict(log, model)
        if output == "csv":
            columns = ["depth", "code", "lithology", "confidence", *(NAMES if probabilities else ())]
            return PlainTextResponse(predictions[list(columns)].to_csv(index=False), media_type="text/csv")
        if output == "las":
            return PlainTextResponse(write_las(log, predictions), media_type="text/plain")

        body = {
            "well": log.name,
            "model": model,
            "samples": len(predictions),
            "top": round(float(predictions["depth"].iloc[0]), 2),
            "base": round(float(predictions["depth"].iloc[-1]), 2),
            "curves_found": log.found,
            "notes": log.notes,
            "intervals": intervals(predictions),
            "depth": predictions["depth"].round(3).tolist(),
            "class": predictions["class"].tolist(),
            "confidence": predictions["confidence"].round(4).tolist(),
            "comparison": predictor.compare(log, predictions),
        }
        if curves:
            body["curves"] = {c: _values(log.frame[c].round(4)) for c in LOG_CURVES if c in log.frame}
            if log.has_labels:
                body["labels"] = _values(log.frame["FORCE_2020_LITHOFACIES_LITHOLOGY"], integer=True)
        if probabilities:
            body["probabilities"] = predictions[list(NAMES)].to_numpy().round(4).tolist()
        return body

    return app


def _values(series: pd.Series, *, integer: bool = False) -> list:
    """JSON has no NaN: missing readings go out as null."""
    cast = int if integer else float
    return [None if pd.isna(v) else cast(v) for v in series.to_numpy()]


def app_from_env() -> FastAPI:
    folder = Path(os.environ.get("TABAQA_MODELS", "models"))
    origins = [o for o in os.environ.get("TABAQA_CORS", "").split(",") if o]
    return create_app(Predictor.load(folder), cors=origins)
