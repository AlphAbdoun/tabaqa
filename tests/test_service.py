from __future__ import annotations

import io

import lasio
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from conftest import synthetic_wells
from tabaqa.api import create_app
from tabaqa.cli import main
from tabaqa.data import LABEL, labels
from tabaqa.features import FeatureBuilder
from tabaqa.las import LasError, read_las
from tabaqa.model import LithologyModel
from tabaqa.predictor import Predictor, intervals
from tabaqa.sequence import SequenceModel, TrainConfig


def las_text(frame: pd.DataFrame, *, rename: dict | None = None, units: dict | None = None, feet: bool = False) -> str:
    las = lasio.LASFile()
    las.well["WELL"].value = str(frame["WELL"].iloc[0])
    depth = frame["DEPTH_MD"].to_numpy() / (0.3048 if feet else 1)
    las.append_curve("DEPT", depth, unit="ft" if feet else "m")
    for curve in ["GR", "RHOB", "NPHI", "DTC", "PEF", "CALI", "RDEP", "RMED", LABEL]:
        if curve in frame:
            name = (rename or {}).get(curve, curve)
            las.append_curve(name, frame[curve].to_numpy(dtype=float), unit=(units or {}).get(curve, ""))
    out = io.StringIO()
    las.write(out, version=2.0)
    return out.getvalue()


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    train = synthetic_wells(wells=6, seed=1)
    penalty = np.full((12, 12), 4.0)
    np.fill_diagonal(penalty, 0.0)
    import joblib

    (folder / "gbm_logs_only").mkdir()
    boosting = LithologyModel(FeatureBuilder(use_groups=False), max_iter=40).fit(train, labels(train))
    joblib.dump(boosting, folder / "gbm_logs_only" / "model.joblib")
    config = TrainConfig(crop=64, batch=16, steps=120, check_every=40, patience=10, threads=2)
    SequenceModel(config).fit(train, labels(train), penalty).save(folder / "sequence")
    np.save(folder / "penalty_matrix.npy", penalty)
    return folder


@pytest.fixture(scope="module")
def client(models):
    return TestClient(create_app(Predictor.load(models)))


@pytest.fixture
def well():
    return synthetic_wells(wells=1, samples=500, seed=7)


def test_aliases_are_mapped_and_units_converted(well):
    text = las_text(
        well.assign(NPHI=well.NPHI * 100, RHOB=well.RHOB * 1000),
        rename={"RHOB": "RHOZ", "NPHI": "TNPH", "DTC": "DT"},
        units={"NPHI": "%", "RHOB": "kg/m3"},
    )
    log = read_las(text)
    assert log.found["RHOB"] == "RHOZ" and log.found["NPHI"] == "TNPH" and log.found["DTC"] == "DT"
    np.testing.assert_allclose(log.frame["NPHI"], well["NPHI"].to_numpy(), rtol=1e-4)
    np.testing.assert_allclose(log.frame["RHOB"], well["RHOB"].to_numpy(), rtol=1e-4)
    assert any("percent" in n for n in log.notes) and any("kg/m3" in n for n in log.notes)


def test_feet_and_coarse_sampling_are_brought_to_the_training_grid(well):
    coarse = well.iloc[::4]
    log = read_las(las_text(coarse, feet=True))
    steps = np.diff(log.frame["DEPTH_MD"].to_numpy())
    assert np.allclose(steps, 0.152, atol=1e-6)
    assert any("feet" in n for n in log.notes) and any("resampled" in n for n in log.notes)
    assert log.frame[LABEL].isin(well[LABEL].unique()).all()


def test_files_without_gamma_ray_are_refused(well):
    with pytest.raises(LasError, match="gamma ray"):
        read_las(las_text(well.drop(columns=["GR"])))
    with pytest.raises(LasError):
        read_las(b"\x00\x01 not a las file")


def test_intervals_merge_thin_stringers():
    predictions = pd.DataFrame({
        "depth": np.arange(10) * 0.152 + 100,
        "class": [2, 2, 2, 2, 0, 2, 2, 2, 5, 5],
        "confidence": np.full(10, 0.9),
    })  # fmt: skip
    rows = intervals(predictions, min_thickness=0.3)
    assert [r["lithology"] for r in rows] == ["Shale", "Limestone"]


def test_predict_returns_intervals_curves_and_comparison(client, well):
    well.loc[well.index[:40], "NPHI"] = np.nan
    response = client.post("/predict", params={"probabilities": True}, files={"file": ("well.las", las_text(well))})
    assert response.status_code == 200
    body = response.json()
    assert body["samples"] == len(well) and len(body["class"]) == len(well)
    assert body["comparison"]["accuracy"] > 0.8
    assert {"GR", "RHOB"} <= set(body["curves"]) and len(body["labels"]) == len(well)
    assert body["intervals"][0]["top"] == pytest.approx(well.DEPTH_MD.min(), abs=0.01)
    assert body["curves"]["NPHI"][:40] == [None] * 40 and isinstance(body["labels"][0], int)
    assert len(body["probabilities"]) == len(well) and len(body["probabilities"][0]) == 12


@pytest.mark.parametrize("model", ["sequence", "boosting"])
def test_every_model_can_be_chosen(client, well, model):
    body = client.post(
        "/predict", params={"model": model, "curves": False}, files={"file": ("w.las", las_text(well))}
    ).json()
    assert body["model"] == model and "curves" not in body


def test_csv_and_las_outputs(client, well):
    csv = client.post(
        "/predict", params={"output": "csv", "probabilities": True}, files={"file": ("w.las", las_text(well))}
    )
    table = pd.read_csv(io.StringIO(csv.text))
    assert len(table) == len(well) and "Shale" in table.columns
    las = client.post("/predict", params={"output": "las"}, files={"file": ("w.las", las_text(well))})
    written = lasio.read(io.StringIO(las.text))
    assert {"LITH_CODE", "LITH_CONF", "GR"} <= {c.mnemonic for c in written.curves}


def test_bad_uploads(client):
    assert client.post("/predict", files={"file": ("x.las", b"garbage")}).status_code == 422
    assert client.post("/predict", params={"model": "magic"}, files={"file": ("x.las", b"x")}).status_code == 422
    assert len(client.get("/classes").json()) == 12


def test_cli_predicts_a_las_file(models, well, tmp_path, capsys):
    path = tmp_path / "well.las"
    path.write_text(las_text(well))
    assert main(["predict", str(path), "--models", str(models), "--out", str(tmp_path / "out.csv")]) == 0
    assert len(pd.read_csv(tmp_path / "out.csv")) == len(well)
    assert "compared_with_file_labels" in capsys.readouterr().out
