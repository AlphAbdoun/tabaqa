from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabaqa.data import CODES, LABEL

# Typical log responses: GR (API), RHOB (g/cc), NPHI (v/v), DTC (us/ft), PEF.
RESPONSES = {
    30000: (45, 2.30, 0.18, 95, 2.0),
    65000: (110, 2.45, 0.35, 110, 3.2),
    70000: (25, 2.62, 0.06, 60, 5.0),
    88000: (10, 2.04, 0.00, 67, 4.7),
}


def synthetic_wells(wells: int = 6, samples: int = 600, seed: int = 0) -> pd.DataFrame:
    """Layer-cake wells: beds of a few lithologies stacked in depth, each with its own log
    signature plus noise, and a gamma ray gain that differs from well to well."""
    rng = np.random.default_rng(seed)
    rows = []
    codes = list(RESPONSES)
    for w in range(wells):
        gain = rng.uniform(0.8, 1.3)
        depth = 500.0
        remaining = samples
        while remaining > 0:
            code = codes[int(rng.integers(len(codes)))]
            thickness = int(min(remaining, rng.integers(15, 60)))
            gr, rhob, nphi, dtc, pef = RESPONSES[code]
            for _ in range(thickness):
                rows.append({
                    "WELL": f"W-{w}", "DEPTH_MD": depth, "X_LOC": 1e5 + w, "Y_LOC": 6e6 + w, "Z_LOC": -depth,
                    "GROUP": "GRP A" if depth < 500 + samples * 0.076 else "GRP B",
                    "CALI": 12 + rng.normal(0, 0.3),
                    "RMED": 10 ** rng.normal(0.3, 0.2), "RDEP": 10 ** rng.normal(0.4, 0.2),
                    "RHOB": rhob + rng.normal(0, 0.03), "GR": gain * (gr + rng.normal(0, 6)),
                    "NPHI": nphi + rng.normal(0, 0.02), "PEF": pef + rng.normal(0, 0.2), "DTC": dtc + rng.normal(0, 3),
                    "SP": rng.normal(0, 5), "BS": 12.25, "DRHO": rng.normal(0, 0.01), "ROP": rng.uniform(10, 40),
                    LABEL: code,
                })  # fmt: skip
                depth += 0.152
            remaining -= thickness
    frame = pd.DataFrame(rows)
    assert set(frame[LABEL]) <= set(CODES)
    return frame


@pytest.fixture
def wells() -> pd.DataFrame:
    return synthetic_wells()


@pytest.fixture
def penalty() -> np.ndarray:
    matrix = np.full((12, 12), 4.0)
    np.fill_diagonal(matrix, 0.0)
    return matrix
