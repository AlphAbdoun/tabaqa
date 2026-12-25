# Tabaqa

Lithology prediction from well logs, with a confidence at every depth. Trained and scored on the FORCE 2020 lithofacies data: 98 training wells and 20 test wells from the Norwegian continental shelf, twelve lithology classes from sandstone to basement.

Work in progress, built in four steps: see [docs/PLAN.md](docs/PLAN.md). Results so far are in [docs/RESULTS.md](docs/RESULTS.md). On the ten hidden test wells, read straight from their LAS files, it labels 77.5% of samples correctly with a penalty score of -0.571.

```bash
pip install -e ".[dev,deep,serve]"
tabaqa fetch --data data
tabaqa train --data data --no-groups --no-cv --save-model models/gbm_logs_only
tabaqa train-sequence --data data --save-model models/sequence
tabaqa predict WELL.las --models models
tabaqa serve --models models
pytest
```

The service, its file handling and its HTTP interface are described in [docs/SERVICE.md](docs/SERVICE.md).

## Data

FORCE 2020 Machine Learning Competition, lithology prediction from well logs (P. Bormann, P. Aursand, F. Dilib and others, 2020), published at github.com/bolgebrygg/Force-2020-Machine-Learning-competition. `tabaqa fetch` downloads the files from that repository and checks each against its SHA-256. The data is not stored in this repository.

## License

MIT
