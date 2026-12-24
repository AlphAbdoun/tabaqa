from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import synthetic_wells
from tabaqa.cli import main
from tabaqa.data import LABEL, NAMES, labels
from tabaqa.experiment import RunConfig, cross_validate, thin
from tabaqa.model import LithologyModel


def test_model_learns_lithologies_on_unseen_wells():
    train, test = synthetic_wells(wells=6, seed=1), synthetic_wells(wells=3, seed=2)
    model = LithologyModel(max_iter=60).fit(train, labels(train))
    accuracy = (model.predict(test) == labels(test)).mean()
    assert accuracy > 0.9


def test_probabilities_cover_all_twelve_classes_and_keep_the_index():
    train = synthetic_wells(wells=3, seed=3)
    model = LithologyModel(max_iter=20).fit(train, labels(train))
    shuffled = train.sample(frac=1.0, random_state=0)
    proba = model.proba(shuffled)
    assert list(proba.columns) == list(NAMES)
    assert proba.index.equals(shuffled.index)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert (proba["Coal"] == 0).all()


def test_thin_keeps_every_nth_sample_per_well(wells):
    thinned = thin(wells, 3)
    assert thinned.groupby("WELL").size().tolist() == [200] * 6


def test_cross_validation_holds_out_wells(wells, penalty):
    result = cross_validate(wells, RunConfig(folds=3, stride=2, max_iter=30), penalty)
    assert result["accuracy"] > 0.85 and result["penalty_score"] > -0.6


def test_predict_needs_fit(wells):
    with pytest.raises(RuntimeError):
        LithologyModel().proba(wells)


def test_cli_trains_and_scores(tmp_path, penalty, capsys):
    train = synthetic_wells(wells=5, seed=4)
    test = synthetic_wells(wells=2, seed=5).assign(WELL=lambda f: "T" + f.WELL)
    train.to_csv(tmp_path / "train.csv", sep=";", index=False)
    test.drop(columns=[LABEL]).to_csv(tmp_path / "leaderboard_test_features.csv", sep=";", index=False)
    test[["WELL", "DEPTH_MD", LABEL]].to_csv(tmp_path / "leaderboard_test_target.csv", sep=";", index=False)
    test.to_csv(tmp_path / "hidden_test.csv", sep=";", index=False)
    np.save(tmp_path / "penalty_matrix.npy", penalty)
    code = main(["train", "--data", str(tmp_path), "--folds", "2", "--max-iter", "20", "--runs", str(tmp_path / "runs"),
                 "--save-model", str(tmp_path / "model")])  # fmt: skip
    assert code == 0
    line = json.loads(capsys.readouterr().out)
    assert {"cross_validation", "leaderboard", "hidden"} <= set(line)
    assert (tmp_path / "model" / "model.joblib").exists()


def test_cli_trains_the_sequence_model(tmp_path, penalty, capsys):
    train = synthetic_wells(wells=8, seed=6)
    test = synthetic_wells(wells=2, seed=7).assign(WELL=lambda f: "T" + f.WELL)
    train.to_csv(tmp_path / "train.csv", sep=";", index=False)
    test.drop(columns=[LABEL]).to_csv(tmp_path / "leaderboard_test_features.csv", sep=";", index=False)
    test[["WELL", "DEPTH_MD", LABEL]].to_csv(tmp_path / "leaderboard_test_target.csv", sep=";", index=False)
    test.to_csv(tmp_path / "hidden_test.csv", sep=";", index=False)
    np.save(tmp_path / "penalty_matrix.npy", penalty)
    args = ["train-sequence", "--data", str(tmp_path), "--steps", "40", "--held-wells", "2",
            "--save-model", str(tmp_path / "seq"), "--runs", str(tmp_path / "runs")]  # fmt: skip
    assert main(args) == 0
    assert set(json.loads(capsys.readouterr().out)) == {"saved", "leaderboard", "hidden"}
    assert (tmp_path / "seq" / "weights.pt").exists()
