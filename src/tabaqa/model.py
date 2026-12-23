"""Gradient boosting over curve features, predicting class probabilities at every depth."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from tabaqa.data import NAMES
from tabaqa.features import FeatureBuilder


@dataclass
class LithologyModel:
    features: FeatureBuilder = field(default_factory=FeatureBuilder)
    max_iter: int = 300
    learning_rate: float = 0.1
    seed: int = 0
    classifier: HistGradientBoostingClassifier | None = None
    columns: list[str] = field(default_factory=list)

    def fit(self, frame: pd.DataFrame, target: np.ndarray) -> LithologyModel:
        """target holds one class index per row of frame, in frame's row order."""
        self.features.fit(frame)
        x = self.features.transform(frame)
        self.columns = list(x.columns)
        categorical = [self.columns.index(c) for c in self.features.categorical] or None
        self.classifier = HistGradientBoostingClassifier(
            max_iter=self.max_iter, learning_rate=self.learning_rate, max_leaf_nodes=63, min_samples_leaf=100,
            l2_regularization=1.0, categorical_features=categorical, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=15, random_state=self.seed,
        )  # fmt: skip
        y = pd.Series(target, index=frame.index).loc[x.index].to_numpy()
        self.classifier.fit(x.to_numpy(np.float32), y)
        return self

    def proba(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Probabilities over all twelve classes, aligned to frame's index; classes never seen in
        training get zero."""
        if self.classifier is None:
            raise RuntimeError("fit the model first")
        x = self.features.transform(frame)[self.columns]
        seen = self.classifier.predict_proba(x.to_numpy(np.float32))
        full = np.zeros((len(x), len(NAMES)), dtype=np.float32)
        full[:, self.classifier.classes_] = seen
        return pd.DataFrame(full, index=x.index, columns=list(NAMES)).loc[frame.index]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.proba(frame).to_numpy().argmax(axis=1)
