# Service

Tabaqa reads a LAS 2.0 file and returns a lithology column with calibrated confidence.

## Command line

```bash
tabaqa predict WELL.las --models models              # prints lithology intervals
tabaqa predict WELL.las --models models --out o.csv  # one row per sample
tabaqa predict WELL.las --models models --out o.las  # the input curves plus LITH_CODE, LITH_CLASS, LITH_CONF
tabaqa serve --models models --port 8000
```

When the file carries FORCE 2020 labels, the prediction is compared with them and the accuracy and penalty score are printed.

## HTTP

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | status, version, available models |
| GET | `/classes` | the 12 classes with their FORCE code and display colour |
| POST | `/predict` | prediction for an uploaded LAS file (multipart field `file`, 60 MB at most) |

Query parameters of `/predict`:

| Name | Values | Default |
|---|---|---|
| `model` | `ensemble`, `sequence`, `boosting` | `ensemble` |
| `output` | `json`, `csv`, `las` | `json` |
| `curves` | include the input curves in JSON | `true` |
| `probabilities` | include the 12 class probabilities | `false` |

```bash
curl -F file=@31_2-10.las "localhost:8000/predict?curves=false"
```

The JSON answer holds `intervals` (top, base, lithology, code, mean confidence; runs thinner than 0.5 m are merged into their neighbours), the per-sample `depth`, `class` and `confidence`, `notes` on anything the reader changed, and `comparison` when the file has labels. A file that cannot be read, or has no gamma ray, gets a 422 with the reason.

## What the reader handles

- Curve names: common aliases such as `RHOZ`, `TNPH`, `DT`, `PE`, `HCAL`, `ILD` and `AT90` are mapped to the training names.
- Units: neutron porosity in percent, density in kg/m3, sonic in us/m and depth in feet are converted, and each conversion is listed in `notes`.
- Sampling: any depth step is resampled to the 0.152 m training grid; labels take the nearest sample.
- Missing curves are listed in `notes`. The ensemble falls back to the sequence model wherever density, neutron or sonic is absent.
- Vertical depth is taken from `Z_LOC`, or from `TVDSS` with its sign reversed.
