# Tabaqa

Lithology from well logs, with a confidence at every depth. Give it a LAS file and it returns the rock type every 15 cm, from sandstone to basement, as JSON, CSV or a new LAS file, and draws it beside the logs in a web viewer.

Trained and scored on the FORCE 2020 lithofacies data: 98 training wells and 20 test wells from the Norwegian continental shelf, twelve lithology classes, scored with the competition's penalty matrix.

![A well in the viewer: log tracks, predicted lithology, confidence and the lithology recorded in the file](docs/img/viewer-well.png)

## Results

On the ten hidden test wells, read straight from their original LAS files with no stratigraphic column, Tabaqa labels **77.5%** of samples correctly with a penalty score of **-0.571**, in 1 to 2 seconds a well. The stated confidence is calibrated: on those wells it is within 3 points of the observed accuracy.

| Model, logs only | Leaderboard | Hidden test |
|---|---|---|
| Gradient boosting on depth-window features | -0.559 | -0.727 |
| Sequence model (dilated convolutions and a bidirectional GRU) | -0.524 | -0.607 |
| Ensemble, chosen per sample | -0.516 | -0.548 |

The sequence model is trained with curve dropout and a penalty-aware loss, so it keeps within about 0.1 of its full score when density, neutron or sonic is missing, while boosting loses up to 0.25. The ensemble averages the two where those three curves were logged and uses the sequence model alone elsewhere. Details, ablations and per-well numbers are in [docs/RESULTS.md](docs/RESULTS.md).

## How it works

```
LAS file -> reader: curve aliases, unit checks, resampling to 0.152 m
         -> features: per-well gamma ray scaling, neutron-density separation, depth windows
         -> gradient boosting  +  sequence model (temperature-calibrated)
         -> per-sample ensemble -> lithology, confidence, 12 probabilities
         -> intervals (runs under 0.5 m merged) -> JSON, CSV or LAS -> viewer
```

## Run it

With Docker, from a clean checkout:

```bash
docker compose up
```

This downloads the data, trains both models on first start (about 20 minutes on 4 CPU cores), serves them on port 8000 and opens the viewer on http://localhost:8080. Drop a LAS file on the page.

Without Docker:

```bash
pip install -e ".[dev,deep,serve]"
tabaqa fetch --data data
tabaqa train --data data --no-groups --no-cv --save-model models/gbm_logs_only
tabaqa train-sequence --data data --save-model models/sequence
tabaqa predict WELL.las --models models          # lithology intervals in the terminal
tabaqa serve --models models                     # HTTP service on :8000
cd viewer && npm ci && npm run dev               # viewer on :5173, calls the service through /api
```

The service, its file handling and its HTTP interface are described in [docs/SERVICE.md](docs/SERVICE.md).

## The viewer

![Zoomed on a carbonate interval: red marks show where the prediction disagrees with the file](docs/img/viewer-detail.png)

- Gamma ray with caliper, deep and medium resistivity on a log scale, density with neutron and PEF, and sonic.
- The predicted lithology with mud-log symbols, its confidence, and the lithology stored in the file when there is one, with disagreements marked in red.
- Scroll to zoom, drag to move, or click an interval or the whole-well column on the right. Hovering a depth shows the readings and the class probabilities there.
- Predictions where gamma ray was not logged are faded. The CSV and LAS buttons download the result.

## Tests

```bash
pytest                          # 35 tests: features, models, ensemble, LAS reader, service
cd viewer && npm test           # scales, decimation, depth runs, zoom
```

CI runs both, checks formatting and builds the Docker images.

## Data

FORCE 2020 Machine Learning Competition, lithology prediction from well logs (P. Bormann, P. Aursand, F. Dilib and others, 2020), published at github.com/bolgebrygg/Force-2020-Machine-Learning-competition. `tabaqa fetch` downloads the files from that repository and checks each against its SHA-256. The data is not stored in this repository.

## License

MIT
