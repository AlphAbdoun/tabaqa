"""Trained models loaded once and applied to a well read from a LAS file."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from tabaqa.data import CODE_TO_INDEX, CODES, LABEL, NAMES
from tabaqa.ensemble import Ensemble
from tabaqa.las import WellLog
from tabaqa.metrics import penalty_score
from tabaqa.sequence import SequenceModel

MODELS = ("ensemble", "sequence", "boosting")

# Conventional lithology colours, so the column reads at a glance on a log plot.
COLOURS = (
    "#f4d03f", "#d4ac0d", "#7f8c8d", "#a3c4bc", "#c39bd3", "#5dade2",
    "#aed6f1", "#f5b7b1", "#e8daef", "#e67e22", "#1c2833", "#922b21",
)  # fmt: skip


class Predictor:
    def __init__(self, ensemble: Ensemble, penalty: np.ndarray | None = None) -> None:
        self.ensemble = ensemble
        self.penalty = penalty

    @classmethod
    def load(cls, folder: Path) -> Predictor:
        folder = Path(folder)
        boosting = joblib.load(folder / "gbm_logs_only" / "model.joblib")
        sequence = SequenceModel.load(folder / "sequence")
        penalty = np.load(folder / "penalty_matrix.npy") if (folder / "penalty_matrix.npy").exists() else None
        return cls(Ensemble(boosting, sequence), penalty)

    def proba(self, log: WellLog, model: str = "ensemble") -> pd.DataFrame:
        if model == "ensemble":
            return self.ensemble.proba(log.frame)
        if model == "sequence":
            return self.ensemble.sequence.proba(log.frame)
        if model == "boosting":
            return self.ensemble.boosting.proba(log.frame)
        raise ValueError(f"unknown model {model}, choose one of {', '.join(MODELS)}")

    def predict(self, log: WellLog, model: str = "ensemble") -> pd.DataFrame:
        proba = self.proba(log, model)
        best = proba.to_numpy().argmax(axis=1)
        return pd.DataFrame({
            "depth": log.frame["DEPTH_MD"].to_numpy(),
            "class": best,
            "code": np.asarray(CODES)[best],
            "lithology": np.asarray(NAMES)[best],
            "confidence": proba.to_numpy().max(axis=1).round(4),
        }).join(proba.reset_index(drop=True).round(4))  # fmt: skip

    def compare(self, log: WellLog, predictions: pd.DataFrame) -> dict | None:
        """Agreement with the lithology column when the file carries one."""
        if not log.has_labels:
            return None
        known = log.frame[LABEL].map(CODE_TO_INDEX)
        mask = known.notna().to_numpy()
        true = known[mask].astype(int).to_numpy()
        pred = predictions["class"].to_numpy()[mask]
        result = {"samples": int(mask.sum()), "accuracy": round(float((true == pred).mean()), 4)}
        if self.penalty is not None:
            result["penalty_score"] = round(penalty_score(true, pred, self.penalty), 4)
        return result


def intervals(predictions: pd.DataFrame, min_thickness: float = 0.5) -> list[dict]:
    """Runs of one lithology as top, base and mean confidence. Runs thinner than min_thickness
    are merged into the run above, as a geologist would not log a 15 cm stringer."""
    runs: list[dict] = []
    depth = predictions["depth"].to_numpy()
    step = float(np.median(np.diff(depth))) if len(depth) > 1 else 0.0
    lith = predictions["class"].to_numpy()
    conf = predictions["confidence"].to_numpy()
    start = 0
    for i in range(1, len(lith) + 1):
        if i == len(lith) or lith[i] != lith[start]:
            runs.append({"top": float(depth[start]), "base": float(depth[i - 1]), "class": int(lith[start]),
                         "confidence": float(conf[start:i].mean()), "samples": i - start})  # fmt: skip
            start = i
    merged: list[dict] = []
    for run in runs:
        thin = run["base"] - run["top"] + step < min_thickness
        if merged and (thin or merged[-1]["class"] == run["class"]):
            last = merged[-1]
            total = last["samples"] + run["samples"]
            last["confidence"] = (last["confidence"] * last["samples"] + run["confidence"] * run["samples"]) / total
            last["samples"], last["base"] = total, run["base"]
        else:
            merged.append(dict(run))
    return [
        {"top": round(r["top"], 2), "base": round(r["base"], 2), "lithology": NAMES[r["class"]],
         "code": CODES[r["class"]], "confidence": round(r["confidence"], 3)}
        for r in merged
    ]  # fmt: skip
