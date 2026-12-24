"""Both models together: averaged when a well has its main curves, the sequence model alone when not."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tabaqa.model import LithologyModel
from tabaqa.sequence import SequenceModel

# Boosting leans on these curves; with any of them mostly absent, its errors outweigh the gain
# of averaging, while the sequence model was trained to work without them.
KEY_CURVES = ("RHOB", "NPHI", "DTC")


@dataclass
class Ensemble:
    boosting: LithologyModel
    sequence: SequenceModel
    weight: float = 0.5
    coverage: float = 0.5

    def complete_wells(self, frame: pd.DataFrame) -> set[str]:
        present = (
            frame.reindex(columns=["WELL", *KEY_CURVES])
            .groupby("WELL")[list(KEY_CURVES)]
            .apply(lambda well: well.notna().mean())
        )
        return set(present.index[(present >= self.coverage).all(axis=1)])

    def proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        sequence = self.sequence.proba(frame)
        complete = frame["WELL"].isin(self.complete_wells(frame)).to_numpy()
        if not complete.any():
            return sequence
        boosting = self.boosting.proba(frame)
        mixed = sequence.to_numpy().copy()
        mixed[complete] = self.weight * boosting.to_numpy()[complete] + (1 - self.weight) * mixed[complete]
        return pd.DataFrame(mixed, index=sequence.index, columns=sequence.columns)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.proba(frame).to_numpy().argmax(axis=1)
