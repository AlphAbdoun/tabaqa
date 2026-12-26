# Plan

Tabaqa predicts the lithology (sandstone, shale, limestone and nine other classes) at every depth of a well from its logs, with a confidence per prediction. It is trained and scored on the FORCE 2020 lithofacies data: 98 training wells and 20 test wells from the Norwegian continental shelf. Built in four steps.

## Day 1: data and baseline
- Fetch the competition files from the official repository with checksums.
- Curve preparation: the curves present in most wells, logarithm of the resistivities, gamma ray rescaled per well, missing curves kept as missing rather than filled.
- Depth context for tabular models: gradients and windowed statistics along depth, computed within each well.
- Validation by well (grouped folds), never by row, since neighbouring samples in one well are near copies.
- Gradient boosting baseline, scored with the competition penalty matrix, accuracy and macro F1, on the two official test sets.

## Day 2: depth-aware models
- Sequence model over depth windows (1D convolutions and a bidirectional GRU) with class weighting.
- Training with random curve dropout so a well that lacks a curve still gets good predictions.
- Penalty-aware loss, temperature scaling for a calibrated confidence per depth.
- Ensemble with boosting that falls back to the sequence model when key curves are missing.

## Day 3: service (done)
- LAS file reader with curve aliases and unit checks.
- FastAPI service: upload a LAS file, get the lithology column with probabilities, as JSON, CSV or a new LAS file.

## Day 4: viewer and packaging (done)
- Web well-log viewer: log tracks, predicted lithology column, confidence, comparison with labels when present.
- Docker Compose, CI, README with results and screenshots.
