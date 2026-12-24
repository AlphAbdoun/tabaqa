from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import synthetic_wells
from tabaqa.data import labels
from tabaqa.metrics import calibration_error
from tabaqa.sequence import INPUTS, LogNet, Scaler, SequenceModel, TrainConfig, curve_table, expected_penalty

SMALL = TrainConfig(crop=64, batch=16, steps=150, check_every=50, patience=10, threads=2)


@pytest.fixture(scope="module")
def trained():
    train = synthetic_wells(wells=6, seed=1)
    stop = synthetic_wells(wells=2, seed=9)
    penalty = np.full((12, 12), 4.0)
    np.fill_diagonal(penalty, 0.0)
    model = SequenceModel(SMALL).fit(train, labels(train), penalty, stop=(stop, labels(stop)))
    return model, penalty


def test_learns_lithology_on_unseen_wells(trained):
    model, _ = trained
    test = synthetic_wells(wells=3, seed=2)
    assert (model.predict(test) == labels(test)).mean() > 0.85
    assert model.history and "stop_score" in model.history[0]


def test_net_keeps_sequence_length():
    out = LogNet(channels=2 * len(INPUTS))(torch.zeros(2, 100, 2 * len(INPUTS)))
    assert out.shape == (2, 100, 12)


def test_scaler_flags_missing_values_and_zeroes_them(wells):
    gappy = wells.drop(columns=["NPHI"])
    encoded = Scaler().fit(curve_table(wells)).encode(curve_table(gappy))
    j = INPUTS.index("NPHI")
    assert (encoded[:, j] == 0).all() and (encoded[:, len(INPUTS) + j] == 1).all()
    assert np.abs(encoded[:, : len(INPUTS)]).max() <= 6


def test_chunked_inference_matches_one_pass(trained):
    model, _ = trained
    well = synthetic_wells(wells=1, samples=900, seed=3)
    whole = model.logits(well, chunk=4096, overlap=256).to_numpy()
    pieces = model.logits(well, chunk=400, overlap=120).to_numpy()
    assert (whole.argmax(1) == pieces.argmax(1)).mean() > 0.97


def test_predictions_keep_the_input_order(trained):
    model, _ = trained
    test = synthetic_wells(wells=2, seed=4)
    shuffled = test.sample(frac=1.0, random_state=1)
    np.testing.assert_array_equal(model.predict(shuffled), model.predict(test.loc[shuffled.index]))


def test_temperature_keeps_predictions_and_improves_calibration(trained):
    model, _ = trained
    held = synthetic_wells(wells=2, seed=5)
    before = model.proba(held).to_numpy()
    model.calibrate(held, labels(held))
    after = model.proba(held).to_numpy()
    assert model.temperature > 0
    np.testing.assert_array_equal(before.argmax(1), after.argmax(1))
    assert calibration_error(after, labels(held)) <= calibration_error(before, labels(held)) + 1e-6


def test_save_and_load_round_trip(trained, tmp_path):
    model, _ = trained
    model.save(tmp_path)
    loaded = SequenceModel.load(tmp_path)
    well = synthetic_wells(wells=1, seed=6)
    np.testing.assert_allclose(model.proba(well).to_numpy(), loaded.proba(well).to_numpy(), rtol=1e-4, atol=1e-6)


def test_expected_penalty():
    penalty = torch.tensor([[0.0, 2.0], [2.0, 0.0]])
    sure_right = torch.tensor([[10.0, -10.0]])
    sure_wrong = torch.tensor([[-10.0, 10.0]])
    target = torch.tensor([0])
    assert expected_penalty(sure_right, target, penalty).item() < 1e-6
    assert expected_penalty(sure_wrong, target, penalty).item() == pytest.approx(2.0, abs=1e-6)


def test_calibration_error_is_zero_when_confidence_matches():
    proba = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert calibration_error(proba, np.array([0, 1])) == 0
    assert calibration_error(proba, np.array([1, 0])) == 1
