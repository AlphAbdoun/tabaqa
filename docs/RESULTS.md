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
