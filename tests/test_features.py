from __future__ import annotations

import numpy as np

from conftest import synthetic_wells
from tabaqa.data import CODE_TO_INDEX, labels
from tabaqa.features import FeatureBuilder
from tabaqa.metrics import penalty_score, report


def test_features_are_computed_within_each_well(wells):
    out = FeatureBuilder().fit(wells).transform(wells)
    first_rows = wells.groupby("WELL").head(1).index
    assert out.loc[first_rows, "GR_N_GRAD"].isna().all()
    assert len(out) == len(wells)
    assert out.columns.is_unique


def test_gamma_ray_is_rescaled_per_well(wells):
    loud = wells.copy()
    loud.loc[loud.WELL == "W-0", "GR"] *= 3
    a = FeatureBuilder().fit(wells).transform(wells)
    b = FeatureBuilder().fit(loud).transform(loud)
    np.testing.assert_allclose(a["GR_N"], b["GR_N"], atol=1e-5)


def test_missing_curves_stay_missing_and_are_flagged(wells):
    gappy = wells.drop(columns=["PEF"])
    out = FeatureBuilder().fit(gappy).transform(gappy)
    assert out["PEF"].isna().all() and (out["PEF_MISSING"] == 1).all()


def test_unseen_groups_become_missing(wells):
    builder = FeatureBuilder().fit(wells)
    other = wells.assign(GROUP="NEW GP.")
    assert builder.transform(other)["GROUP"].isna().all()
    assert builder.to_dict()["groups"] == ["GRP A", "GRP B"]


def test_options_drop_columns(wells):
    out = FeatureBuilder(use_groups=False, use_depth=False).fit(wells).transform(wells)
    assert not {"GROUP", "DEPTH_MD", "TVD"} & set(out.columns)


def test_labels_follow_penalty_matrix_order():
    frame = synthetic_wells(wells=1, samples=100)
    assert set(labels(frame)) <= {CODE_TO_INDEX[c] for c in (30000, 65000, 70000, 88000)}


def test_penalty_score(penalty):
    true = np.array([0, 1, 2, 2])
    assert penalty_score(true, true, penalty) == 0
    assert penalty_score(true, np.array([0, 1, 2, 3]), penalty) == -1.0
    result = report(true, np.array([0, 1, 2, 3]), penalty)
    assert result["accuracy"] == 0.75 and set(result["f1_by_class"]) == {"Sandstone", "Sandstone/Shale", "Shale"}
