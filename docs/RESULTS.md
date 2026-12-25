# Results

Scores use the FORCE 2020 penalty matrix: minus the mean penalty over all samples, so 0 is perfect and a geologically mild mistake (shale for sandstone/shale) costs less than a severe one (shale for halite). Accuracy and macro F1 are over the classes present in each set.

## Day 1: gradient boosting baseline

Features: twelve common curves (resistivities in log10), gamma ray rescaled per well, neutron-density separation, missing-curve flags, gradients and 5 and 21 sample windowed means and spreads along depth, measured and vertical depth, and optionally the stratigraphic group. Trained on every second sample of the 98 training wells.

| Inputs | Evaluation | Wells | Penalty score | Accuracy | Macro F1 |
|---|---|---|---|---|---|
| Logs + stratigraphic group | 5-fold, whole wells held out | 98 | -0.699 | 0.729 | 0.450 |
| Logs + stratigraphic group | Leaderboard test | 10 | -0.526 | 0.795 | 0.456 |
| Logs + stratigraphic group | Hidden test | 10 | -0.516 | 0.789 | 0.560 |
| Logs only | Leaderboard test | 10 | -0.559 | 0.780 | 0.430 |
| Logs only | Hidden test | 10 | -0.727 | 0.737 | 0.453 |

What it shows:

- **Grouped cross-validation is the honest number.** Held-out training wells score worse than the official test wells because the 98 training wells span far more geology than either set of ten. A row-level split would have reported near-perfect accuracy, since samples 15 cm apart are nearly identical.
- **Stratigraphy carries a lot.** Without the group column the hidden-test score drops from -0.516 to -0.727, mostly through confusions between carbonates and marl. LAS files from the field often lack that column, which is what day 2 works on: depth context learned by a sequence model, and training that survives missing curves.
- **Rare classes are the weak point.** Dolomite (0.1 % of training samples) is never found, sandstone/shale and marl sit around 0.3, while shale, sandstone, halite and coal reach 0.75 to 0.95 on the hidden wells.

Reproduce:

```bash
tabaqa fetch --data data
tabaqa train --data data --save-model models/gbm
tabaqa train --data data --no-groups --no-cv --save-model models/gbm_logs_only
```

## Day 2: depth-aware model and missing curves

The sequence model reads 13 curves and their missing flags as a sequence along depth: five dilated residual convolutions (about 18 m of context), then a bidirectional GRU over the interval. Training uses random 39 m intervals, blanks each curve except gamma ray for a whole interval with probability 0.2, and adds the expected penalty under the predicted distribution to the cross-entropy, so the loss weighs mistakes the way the score does. Ten training wells are held out: five stop training early, five fit a temperature that calibrates the confidence. No stratigraphic column is used.

### Logs only

| Model | Leaderboard score | Hidden score | Hidden accuracy | Hidden calibration error |
|---|---|---|---|---|
| Gradient boosting | -0.559 | -0.727 | 0.737 | 0.123 |
| Sequence model | -0.524 | -0.607 | 0.762 | 0.045 |
| Average of the two | -0.511 | -0.564 | 0.781 | 0.044 |
| Per-well ensemble | -0.531 | -0.553 | 0.784 | 0.028 |
| Reference: boosting with stratigraphic group (day 1) | -0.526 | -0.516 | 0.789 | |

- **The sequence model closes most of the gap left by the missing stratigraphy.** On the hidden wells it improves the logs-only score from -0.727 to -0.607, and combined with boosting to -0.553, against -0.516 for boosting that is given the stratigraphic group.
- **Confidence means what it says.** Calibration error (the gap between stated confidence and observed accuracy) falls from 0.120 before temperature scaling to 0.045 after, and to 0.028 for the ensemble. Boosting alone is over-confident at 0.123.
- The per-well ensemble averages the two models in wells that have density, neutron and sonic over most of their depth (8 of 10 wells in each test set) and uses the sequence model alone elsewhere.

### Hidden test wells with curves removed

Each curve is deleted from all ten hidden wells before prediction.

| Curves removed | Gradient boosting | Sequence model | Average |
|---|---|---|---|
| none | -0.727 | -0.607 | -0.564 |
| NPHI | -0.848 | -0.702 | -0.681 |
| PEF | -0.734 | -0.587 | -0.564 |
| DTC | -0.822 | -0.598 | -0.749 |
| RHOB and NPHI | -0.895 | -0.697 | -0.707 |
| PEF, DTC and NPHI | -0.979 | -0.730 | -0.884 |

Curve dropout during training is what keeps the sequence model within about 0.1 of its full-curve score while boosting loses up to 0.25. Plain averaging inherits boosting's losses, which is why the ensemble switches to the sequence model when a key curve is missing; with DTC or three curves removed it scores the same as the sequence model alone.

Reproduce:

```bash
tabaqa train --data data --no-groups --no-cv --save-model models/gbm_logs_only
tabaqa train-sequence --data data --save-model models/sequence
```

Training the sequence model takes about 15 minutes on 4 CPU cores.

## Day 3: predicting from LAS files

The day 2 ensemble chose a model for a whole well. It now chooses per sample: the two models are averaged wherever density, neutron and sonic all have a reading, and the sequence model is used alone elsewhere. Partly logged wells keep the gain of averaging over the logged interval.

| Ensemble | Leaderboard | Hidden test | Hidden accuracy | Calibration error |
|---|---|---|---|---|
| Per well (day 2) | -0.531 | -0.553 | 0.784 | 0.028 |
| Per sample | -0.516 | -0.548 | 0.784 | 0.028 |

### The hidden test wells, read from their original LAS files

Each well goes through the full service path: LAS reader, unit checks, resampling, prediction, and comparison with the labels stored in the file.

| Well | Labelled samples | Accuracy | Penalty score | Seconds |
|---|---|---|---|---|
| 15/9-23 | 11,063 | 0.804 | -0.439 | 1.9 |
| 16/2-7 | 11,683 | 0.814 | -0.478 | 1.3 |
| 16/7-6 | 10,222 | 0.734 | -0.534 | 1.4 |
| 17/4-1 | 17,271 | 0.724 | -0.815 | 2.1 |
| 25/10-9 | 10,788 | 0.752 | -0.731 | 1.7 |
| 31/2-10 | 9,033 | 0.909 | -0.256 | 1.0 |
| 31/2-21 S | 7,840 | 0.672 | -0.811 | 2.0 |
| 34/3-2 S | 12,229 | 0.898 | -0.263 | 2.3 |
| 35/11-5 | 21,770 | 0.707 | -0.689 | 2.0 |
| 35/9-7 | 10,677 | 0.806 | -0.494 | 1.7 |
| **All, weighted by samples** | 122,576 | **0.775** | **-0.571** | |

On the labelled depths the LAS curves match the competition tables exactly. The score differs from the -0.548 above because a LAS file holds the whole logged well, often from near the sea floor, while the tables keep only the labelled interval. Per-well normalisation of gamma ray and the sequence model's context therefore see more of the well. Reading vertical depth from the file matters: without it the weighted score was -0.621.

Reproduce one well:

```bash
tabaqa predict 31_2-10.las --models models
```
