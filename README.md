# Tabaqa

Lithology prediction from well logs, with a confidence at every depth. Trained and scored on the FORCE 2020 lithofacies data: 98 training wells and 20 test wells from the Norwegian continental shelf, twelve lithology classes from sandstone to basement.

Work in progress, built in four steps: see [docs/PLAN.md](docs/PLAN.md). Results so far are in [docs/RESULTS.md](docs/RESULTS.md).

```bash
pip install -e ".[dev,deep]"
tabaqa fetch --data data
tabaqa train --data data --save-model models/gbm
tabaqa train-sequence --data data --save-model models/sequence
pytest
```

## Data

FORCE 2020 Machine Learning Competition, lithology prediction from well logs (P. Bormann, P. Aursand, F. Dilib and others, 2020), published at github.com/bolgebrygg/Force-2020-Machine-Learning-competition. `tabaqa fetch` downloads the files from that repository and checks each against its SHA-256. The data is not stored in this repository.

## License

MIT
