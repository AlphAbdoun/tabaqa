from __future__ import annotations

import numpy as np
import pandas as pd

from conftest import synthetic_wells
from tabaqa.data import NAMES
from tabaqa.ensemble import Ensemble


class Fixed:
    def __init__(self, column: int) -> None:
        self.column = column

    def proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = np.zeros((len(frame), len(NAMES)), dtype=np.float32)
        out[:, self.column] = 1.0
        return pd.DataFrame(out, index=frame.index, columns=list(NAMES))


def test_wells_missing_a_key_curve_use_the_sequence_model_alone():
    wells = synthetic_wells(wells=2, seed=1)
    wells.loc[wells.WELL == "W-1", "NPHI"] = np.nan
    ensemble = Ensemble(Fixed(0), Fixed(2), weight=0.6)
    assert ensemble.complete_wells(wells) == {"W-0"}
    proba = ensemble.proba(wells)
    complete = (wells.WELL == "W-0").to_numpy()
    np.testing.assert_allclose(proba.to_numpy()[complete, 0], 0.6)
    np.testing.assert_allclose(proba.to_numpy()[~complete, 2], 1.0)
    assert (ensemble.predict(wells)[complete] == 0).all()


def test_a_missing_column_counts_as_missing():
    wells = synthetic_wells(wells=1, seed=2).drop(columns=["DTC"])
    assert Ensemble(Fixed(0), Fixed(1)).complete_wells(wells) == set()
