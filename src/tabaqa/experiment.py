"""Grouped cross-validation by well and scoring on the two official test sets."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from tabaqa.data import labels, load, penalty_matrix
from tabaqa.features import FeatureBuilder
from tabaqa.metrics import report
from tabaqa.model import LithologyModel


@dataclass(frozen=True)
class RunConfig:
    use_groups: bool = True
    use_depth: bool = True
    folds: int = 5
    stride: int = 2
    max_iter: int = 300
    seed: int = 0


def thin(frame: pd.DataFrame, stride: int) -> pd.DataFrame:
    """Every stride-th sample of each well. Neighbouring samples 15 cm apart carry almost the
    same information, so this halves training time at no measurable cost."""
    if stride <= 1:
        return frame
    position = frame.groupby("WELL").cumcount()
    return frame[position % stride == 0]


def make_model(config: RunConfig) -> LithologyModel:
    builder = FeatureBuilder(use_groups=config.use_groups, use_depth=config.use_depth)
    return LithologyModel(builder, max_iter=config.max_iter, seed=config.seed)


def cross_validate(frame: pd.DataFrame, config: RunConfig, penalty: np.ndarray) -> dict:
    """Each fold holds out whole wells; predictions are scored on every sample of those wells."""
    y = labels(frame)
    wells = frame["WELL"].to_numpy()
    pred = np.empty(len(frame), dtype=np.int64)
    for train_idx, test_idx in GroupKFold(n_splits=config.folds).split(frame, y, wells):
        part = thin(frame.iloc[train_idx], config.stride)
        model = make_model(config).fit(part, labels(part))
        pred[test_idx] = model.predict(frame.iloc[test_idx])
    return report(y, pred, penalty)


def run(config: RunConfig, root: Path, model_dir: Path | None = None, cv: bool = True) -> dict:
    started = time.perf_counter()
    data = load(root)
    penalty = penalty_matrix(root)
    record: dict = {"config": asdict(config)}
    if cv:
        record["cross_validation"] = cross_validate(data["train"], config, penalty)

    part = thin(data["train"], config.stride)
    model = make_model(config).fit(part, labels(part))
    for name in ("leaderboard", "hidden"):
        frame = data[name]
        record[name] = report(labels(frame), model.predict(frame), penalty)
    if model_dir is not None:
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_dir / "model.joblib")
        (model_dir / "model.json").write_text(
            json.dumps({"config": asdict(config), "columns": model.columns}, indent=2)
        )
    record["seconds"] = round(time.perf_counter() - started, 1)
    record["finished"] = datetime.now(UTC).isoformat(timespec="seconds")
    return record


def save(record: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    cfg = record["config"]
    stamp = record["finished"].replace(":", "").replace("-", "")
    name = f"{stamp}_gbm_groups{int(cfg['use_groups'])}_depth{int(cfg['use_depth'])}.json"
    path = folder / name
    path.write_text(json.dumps(record, indent=2) + "\n")
    return path
