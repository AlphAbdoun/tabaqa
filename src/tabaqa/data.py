"""FORCE 2020 lithofacies data: download, checksums, lithology classes and the penalty matrix."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = "https://raw.githubusercontent.com/bolgebrygg/Force-2020-Machine-Learning-competition/master/lithology_competition/data"
FILES = {
    "train.zip": "e996c8466f2d0dc7116daa71485cc90c31fcfac6345a5bb33165026478b642e9",
    "leaderboard_test_features.csv": "4688d93728feab7e86855b9315ddfc8b498387927954235f7dbbfa2216550781",
    "leaderboard_test_target.csv": "4fe5e59809d98eb9b8b0a3836776bd52e5c7e63ffefa31476fa17011a27ef382",
    "hidden_test.csv": "c75e817bfefcabd2bacdefd9e1c74dbd829d24543646bf0b85ef8fbf5c06f069",
    "penalty_matrix.npy": "c312481af94d3557616b7ed79b5d1a12afee380fd471188785ab31874f159d43",
}
TRAIN_CSV_SHA256 = "f72eaa9d4d30b0990b553333baaac7d129f2a2c5bce96fd580b31592658641da"

LABEL = "FORCE_2020_LITHOFACIES_LITHOLOGY"

# Class order of the competition penalty matrix.
CODES = (30000, 65030, 65000, 80000, 74000, 70000, 70032, 88000, 86000, 99000, 90000, 93000)
NAMES = (
    "Sandstone", "Sandstone/Shale", "Shale", "Marl", "Dolomite", "Limestone",
    "Chalk", "Halite", "Anhydrite", "Tuff", "Coal", "Basement",
)  # fmt: skip
CODE_TO_INDEX = {code: i for i, code in enumerate(CODES)}


class ChecksumError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(target: Path, source: str = SOURCE) -> Path:
    """Download the competition files into target, verify them and unpack the training set."""
    target.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        if name == "train.zip" and (target / "train.csv").exists():
            continue
        path = target / name
        if not path.exists():
            partial = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(f"{source}/{name}", partial)
            partial.replace(path)
        if sha256(path) != expected:
            raise ChecksumError(f"{name} does not match its checksum")
    train = target / "train.csv"
    if not train.exists():
        with zipfile.ZipFile(target / "train.zip") as archive:
            archive.extract("train.csv", target)
    if sha256(train) != TRAIN_CSV_SHA256:
        raise ChecksumError("train.csv does not match its checksum")
    return target


def read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=";", low_memory=False)
    return frame.sort_values(["WELL", "DEPTH_MD"], kind="stable").reset_index(drop=True)


def labels(frame: pd.DataFrame) -> np.ndarray:
    """Lithology codes as class indices in penalty-matrix order."""
    return frame[LABEL].map(CODE_TO_INDEX).to_numpy(np.int64)


def load(root: Path) -> dict[str, pd.DataFrame]:
    """The training wells and the two official test sets, each with its labels attached."""
    train = read(root / "train.csv")
    leaderboard = read(root / "leaderboard_test_features.csv")
    target = pd.read_csv(root / "leaderboard_test_target.csv", sep=";")
    leaderboard = leaderboard.merge(target[["WELL", "DEPTH_MD", LABEL]], on=["WELL", "DEPTH_MD"], how="left")
    hidden = read(root / "hidden_test.csv")
    return {"train": train, "leaderboard": leaderboard, "hidden": hidden}


def penalty_matrix(root: Path) -> np.ndarray:
    return np.load(root / "penalty_matrix.npy")
