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


def test_samples_missing_a_key_curve_use_the_sequence_model_alone():
    wells = synthetic_wells(wells=2, seed=1)
    wells.loc[wells.WELL == "W-1", "NPHI"] = np.nan
    wells.loc[wells.index[:50], "DTC"] = np.nan
    ensemble = Ensemble(Fixed(0), Fixed(2), weight=0.6)
    complete = ((wells.WELL == "W-0") & wells.DTC.notna()).to_numpy()
    np.testing.assert_array_equal(ensemble.complete(wells), complete)
    proba = ensemble.proba(wells)
    np.testing.assert_allclose(proba.to_numpy()[complete, 0], 0.6)
    np.testing.assert_allclose(proba.to_numpy()[~complete, 2], 1.0)
    assert (ensemble.predict(wells)[complete] == 0).all()


def test_a_missing_column_counts_as_missing():
    wells = synthetic_wells(wells=1, seed=2).drop(columns=["DTC"])
    assert not Ensemble(Fixed(0), Fixed(1)).complete(wells).any()
