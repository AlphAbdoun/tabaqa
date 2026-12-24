"""Depth-aware model: dilated convolutions and a bidirectional GRU over whole intervals of a well.

The boosting model sees a sample and a few windowed summaries of its neighbours. This model reads
the log as a sequence, so it can learn bed boundaries, typical successions and the shape of a
curve over tens of metres, which is what a petrophysicist looks at when the stratigraphy is unknown.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from tabaqa.data import NAMES
from tabaqa.features import CURVES, RESISTIVITY, _per_well_gamma

INPUTS = [*CURVES, "GR_N", "ND_SEP"]
# Gamma ray is in practically every well and anchors the model, so it is never dropped.
DROPPABLE = [c for c in INPUTS if c not in ("GR", "GR_N")]


def curve_table(frame: pd.DataFrame) -> pd.DataFrame:
    """The raw inputs of the sequence model, sorted by well and depth, missing values kept."""
    frame = frame.sort_values(["WELL", "DEPTH_MD"], kind="stable")
    out = pd.DataFrame(index=frame.index)
    for curve in CURVES:
        out[curve] = frame[curve].astype("float32") if curve in frame else np.float32(np.nan)
    for curve in RESISTIVITY:
        out[curve] = np.log10(out[curve].clip(lower=1e-3))
    out["GR_N"] = _per_well_gamma(frame)
    out["ND_SEP"] = out["NPHI"] - (2.65 - out["RHOB"]) / 1.65
    return out


@dataclass
class Scaler:
    """Robust per-curve scaling fitted on training wells: median and interquartile range, then
    clipping, so a washed-out density reading of 0.5 g/cc cannot dominate a batch."""

    median: list[float] = field(default_factory=list)
    spread: list[float] = field(default_factory=list)

    def fit(self, table: pd.DataFrame) -> Scaler:
        q1, q2, q3 = (table[INPUTS].quantile(q) for q in (0.25, 0.5, 0.75))
        self.median = q2.fillna(0).tolist()
        self.spread = (q3 - q1).replace(0, 1).fillna(1).tolist()
        return self

    def encode(self, table: pd.DataFrame) -> np.ndarray:
        """Channels: scaled values with missing set to 0, then one missing flag per curve."""
        values = (table[INPUTS].to_numpy(np.float32) - np.float32(self.median)) / np.float32(self.spread)
        missing = np.isnan(values)
        values = np.clip(np.nan_to_num(values, nan=0.0), -6, 6)
        return np.concatenate([values, missing.astype(np.float32)], axis=1)


class _Block(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation)
        self.norm = nn.BatchNorm1d(width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(F.gelu(self.norm(self.conv(x))))


class LogNet(nn.Module):
    """Receptive field of the convolutions: about 120 samples (18 m); the GRU then carries
    context along the whole interval in both directions."""

    def __init__(self, channels: int, classes: int = len(NAMES), width: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.stem = nn.Conv1d(channels, width, 1)
        self.blocks = nn.Sequential(*(_Block(width, d, dropout) for d in (1, 2, 4, 8, 16)))
        self.gru = nn.GRU(width, width, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * width, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.stem(x.transpose(1, 2))).transpose(1, 2)
        h, _ = self.gru(h)
        return self.head(h)


def expected_penalty(logits: torch.Tensor, target: torch.Tensor, penalty: torch.Tensor) -> torch.Tensor:
    """Mean penalty under the predicted distribution: a differentiable stand-in for the
    competition score, so confusing shale with halite costs more than with sandstone/shale."""
    return (F.softmax(logits, dim=-1) * penalty[target]).sum(dim=-1).mean()


@dataclass
class TrainConfig:
    crop: int = 256
    batch: int = 32
    steps: int = 4000
    check_every: int = 250
    patience: int = 4
    learning_rate: float = 2e-3
    penalty_weight: float = 0.5
    curve_dropout: float = 0.2
    seed: int = 0
    threads: int | None = None


class SequenceModel:
    def __init__(self, config: TrainConfig | None = None) -> None:
        self.config = config or TrainConfig()
        self.scaler = Scaler()
        self.net: LogNet | None = None
        self.temperature = 1.0
        self.history: list[dict] = []

    def _wells(self, frame: pd.DataFrame, target: np.ndarray | None) -> list[tuple[np.ndarray, np.ndarray | None]]:
        table = curve_table(frame)
        encoded = self.scaler.encode(table)
        order = table.index
        y = pd.Series(target, index=frame.index).loc[order].to_numpy() if target is not None else None
        wells = frame.loc[order, "WELL"].to_numpy()
        out = []
        for well in pd.unique(wells):
            mask = wells == well
            out.append((encoded[mask], None if y is None else y[mask]))
        return out

    def _crop(self, wells, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """Random intervals from random wells, weighted by well length; some curves are blanked
        out for the whole crop so the model learns to cope with wells that never logged them."""
        cfg = self.config
        lengths = np.array([len(x) for x, _ in wells], dtype=np.float64)
        picks = rng.choice(len(wells), size=cfg.batch, p=lengths / lengths.sum())
        xs, ys = [], []
        n_values = len(INPUTS)
        droppable = [INPUTS.index(c) for c in DROPPABLE]
        for i in picks:
            x, y = wells[i]
            start = int(rng.integers(0, max(1, len(x) - cfg.crop)))
            cx, cy = x[start : start + cfg.crop].copy(), y[start : start + cfg.crop]
            if len(cx) < cfg.crop:
                pad = cfg.crop - len(cx)
                cx = np.pad(cx, ((0, pad), (0, 0)))
                cy = np.pad(cy, (0, pad), constant_values=-100)
            for j in droppable:
                if rng.random() < cfg.curve_dropout:
                    cx[:, j] = 0.0
                    cx[:, n_values + j] = 1.0
            xs.append(cx)
            ys.append(cy)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys).astype(np.int64))

    def fit(
        self,
        frame: pd.DataFrame,
        target: np.ndarray,
        penalty: np.ndarray,
        stop: tuple[pd.DataFrame, np.ndarray] | None = None,
    ) -> SequenceModel:
        cfg = self.config
        if cfg.threads:
            torch.set_num_threads(cfg.threads)
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        self.scaler.fit(curve_table(frame))
        wells = self._wells(frame, target)
        self.net = LogNet(2 * len(INPUTS))
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=cfg.learning_rate, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=cfg.learning_rate, total_steps=cfg.steps)
        pen = torch.tensor(penalty, dtype=torch.float32)

        best, best_score, waited, started = None, -np.inf, 0, time.perf_counter()
        self.history = []
        for step in range(1, cfg.steps + 1):
            self.net.train()
            x, y = self._crop(wells, rng)
            logits = self.net(x)
            valid = y >= 0
            loss = F.cross_entropy(logits[valid], y[valid])
            if cfg.penalty_weight:
                loss = loss + cfg.penalty_weight * expected_penalty(logits[valid], y[valid], pen)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            if stop is not None and step % cfg.check_every == 0:
                pred = self.predict(stop[0])
                score = float(-np.mean(penalty[stop[1], pred]))
                self.history.append(
                    {"step": step, "loss": round(loss.item(), 4), "stop_score": round(score, 4),
                     "seconds": round(time.perf_counter() - started, 1)}
                )  # fmt: skip
                if score > best_score + 1e-4:
                    best, best_score, waited = copy.deepcopy(self.net.state_dict()), score, 0
                else:
                    waited += 1
                    if waited >= cfg.patience:
                        break
        if best is not None:
            self.net.load_state_dict(best)
        return self

    @torch.no_grad()
    def logits(self, frame: pd.DataFrame, chunk: int = 4096, overlap: int = 256) -> pd.DataFrame:
        """Whole wells in overlapping chunks; each sample takes the chunk where it sits furthest
        from an edge, so no prediction is made without context on both sides."""
        if self.net is None:
            raise RuntimeError("fit or load the model first")
        self.net.eval()
        table = curve_table(frame)
        encoded = self.scaler.encode(table)
        wells = frame.loc[table.index, "WELL"].to_numpy()
        out = np.zeros((len(table), len(NAMES)), dtype=np.float32)
        for well in pd.unique(wells):
            rows = np.flatnonzero(wells == well)
            x = encoded[rows]
            n = len(x)
            result = np.zeros((n, len(NAMES)), dtype=np.float32)
            step = chunk - 2 * overlap
            for start in range(0, n, step):
                lo, hi = max(0, start - overlap), min(n, start + step + overlap)
                piece = self.net(torch.from_numpy(x[lo:hi])[None])[0].numpy()
                keep_hi = min(n, start + step)
                result[start:keep_hi] = piece[start - lo : keep_hi - lo]
            out[rows] = result
        return pd.DataFrame(out, index=table.index, columns=list(NAMES)).loc[frame.index]

    def proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        logits = self.logits(frame)
        scaled = torch.softmax(torch.from_numpy(logits.to_numpy()) / self.temperature, dim=1).numpy()
        return pd.DataFrame(scaled, index=logits.index, columns=logits.columns)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.logits(frame).to_numpy().argmax(axis=1)

    def calibrate(self, frame: pd.DataFrame, target: np.ndarray) -> float:
        """Temperature scaling on wells the model did not train on: one scalar that makes the
        stated confidence match how often the model is right, without changing any prediction."""
        logits = torch.from_numpy(self.logits(frame).to_numpy())
        y = torch.from_numpy(np.asarray(target, dtype=np.int64))
        log_t = torch.zeros(1, requires_grad=True)
        optimiser = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

        def closure():
            optimiser.zero_grad()
            loss = F.cross_entropy(logits / log_t.exp(), y)
            loss.backward()
            return loss

        optimiser.step(closure)
        self.temperature = float(log_t.exp().item())
        return self.temperature

    def save(self, folder: Path) -> None:
        if self.net is None:
            raise RuntimeError("nothing to save")
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), folder / "weights.pt")
        meta = {
            "config": asdict(self.config),
            "scaler": asdict(self.scaler),
            "temperature": self.temperature,
            "inputs": INPUTS,
        }
        (folder / "sequence.json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def load(cls, folder: Path) -> SequenceModel:
        meta = json.loads((folder / "sequence.json").read_text())
        model = cls(TrainConfig(**meta["config"]))
        model.scaler = Scaler(**meta["scaler"])
        model.temperature = meta["temperature"]
        model.net = LogNet(2 * len(INPUTS))
        model.net.load_state_dict(torch.load(folder / "weights.pt", weights_only=True))
        return model
