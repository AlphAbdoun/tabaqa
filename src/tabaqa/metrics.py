"""Scores for lithology predictions."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from tabaqa.data import NAMES


def penalty_score(true: np.ndarray, pred: np.ndarray, penalty: np.ndarray) -> float:
    """FORCE 2020 score: minus the mean penalty. Zero is perfect; confusing shale with sandstone
    costs less than confusing it with halite, as a geologist would weigh the errors."""
    return float(-np.mean(penalty[true, pred]))


def report(true: np.ndarray, pred: np.ndarray, penalty: np.ndarray) -> dict:
    classes = np.arange(len(NAMES))
    per_class = f1_score(true, pred, labels=classes, average=None, zero_division=0)
    present = np.isin(classes, np.unique(true))
    return {
        "penalty_score": round(penalty_score(true, pred, penalty), 4),
        "accuracy": round(float(accuracy_score(true, pred)), 4),
        "macro_f1": round(float(per_class[present].mean()), 4),
        "f1_by_class": {NAMES[i]: round(float(per_class[i]), 3) for i in classes if present[i]},
        "confusion": confusion_matrix(true, pred, labels=classes).tolist(),
    }


def calibration_error(proba: np.ndarray, true: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: the gap between stated confidence and observed accuracy,
    averaged over confidence bins weighted by how many samples fall in each."""
    confidence = proba.max(axis=1)
    correct = proba.argmax(axis=1) == true
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(confidence, edges[1:-1]), 0, bins - 1)
    gap = 0.0
    for b in range(bins):
        inside = which == b
        if inside.any():
            gap += inside.mean() * abs(correct[inside].mean() - confidence[inside].mean())
    return float(gap)
