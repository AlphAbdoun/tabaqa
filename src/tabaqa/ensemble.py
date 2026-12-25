"""Both models together: averaged where the main curves were logged, the sequence model alone elsewhere."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tabaqa.model import LithologyModel
from tabaqa.sequence import SequenceModel

# Boosting leans on these curves; where any of them is absent its errors outweigh the gain of
# averaging, while the sequence model was trained to work without them.
KEY_CURVES = ("RHOB", "NPHI", "DTC")


@dataclass
class Ensemble:
    boosting: LithologyModel
    sequence: SequenceModel
    weight: float = 0.5

    @staticmethod
    def complete(frame: pd.DataFrame) -> np.ndarray:
        """Samples where every key curve has a reading."""
        return frame.reindex(columns=list(KEY_CURVES)).notna().all(axis=1).to_numpy()

    def proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        sequence = self.sequence.proba(frame)
        complete = self.complete(frame)
        if not complete.any():
            return sequence
        boosting = self.boosting.proba(frame)
        mixed = sequence.to_numpy().copy()
        mixed[complete] = self.weight * boosting.to_numpy()[complete] + (1 - self.weight) * mixed[complete]
        return pd.DataFrame(mixed, index=sequence.index, columns=sequence.columns)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.proba(frame).to_numpy().argmax(axis=1)
