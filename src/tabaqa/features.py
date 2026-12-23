"""Curve preparation and depth-context features, always computed within one well."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Curves recorded in at least about half of the wells; the rarer ones would mostly be missing.
CURVES = ["CALI", "RMED", "RDEP", "RHOB", "GR", "NPHI", "PEF", "DTC", "SP", "BS", "DRHO", "ROP"]
RESISTIVITY = ["RMED", "RDEP"]
CONTEXT = ["GR_N", "RHOB", "NPHI", "DTC", "PEF", "RDEP"]
WINDOWS = (5, 21)
FLAGGED = ["RHOB", "NPHI", "PEF", "DTC"]


@dataclass
class FeatureBuilder:
    """Turns raw logs into model inputs. The only fitted state is the list of stratigraphic
    groups seen in training, so unseen groups map to missing instead of a wrong code."""

    use_groups: bool = True
    use_depth: bool = True
    groups: list[str] = field(default_factory=list)

    def fit(self, frame: pd.DataFrame) -> FeatureBuilder:
        if self.use_groups and "GROUP" in frame:
            self.groups = sorted(frame["GROUP"].dropna().astype(str).unique())
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.sort_values(["WELL", "DEPTH_MD"], kind="stable")
        out = pd.DataFrame(index=frame.index)
        for curve in CURVES:
            out[curve] = frame[curve].astype("float32") if curve in frame else np.float32(np.nan)
        for curve in RESISTIVITY:
            out[curve] = np.log10(out[curve].clip(lower=1e-3))
        out["GR_N"] = _per_well_gamma(frame)
        # Neutron-density separation: near zero in clean sandstone, positive in shale, negative with gas.
        out["ND_SEP"] = out["NPHI"] - (2.65 - out["RHOB"]) / 1.65
        for curve in FLAGGED:
            out[f"{curve}_MISSING"] = out[curve].isna().astype("float32")

        wells = frame["WELL"].to_numpy()
        grouped = out[CONTEXT].groupby(wells, sort=False)
        for curve in CONTEXT:
            out[f"{curve}_GRAD"] = grouped[curve].diff().astype("float32")
        for window in WINDOWS:
            rolled = grouped.rolling(window, center=True, min_periods=1)
            means = rolled.mean().reset_index(level=0, drop=True).loc[out.index]
            stds = rolled.std().reset_index(level=0, drop=True).loc[out.index]
            for curve in CONTEXT:
                out[f"{curve}_MEAN{window}"] = means[curve].astype("float32")
                out[f"{curve}_STD{window}"] = stds[curve].astype("float32")

        if self.use_depth:
            out["DEPTH_MD"] = frame["DEPTH_MD"].astype("float32")
            z = frame["Z_LOC"] if "Z_LOC" in frame else pd.Series(np.nan, index=frame.index)
            out["TVD"] = (-z).astype("float32")
        if self.use_groups:
            known = {name: i for i, name in enumerate(self.groups)}
            raw = frame["GROUP"].astype(str) if "GROUP" in frame else pd.Series("", index=frame.index)
            out["GROUP"] = raw.map(known).astype("float32")
        return out

    @property
    def categorical(self) -> list[str]:
        return ["GROUP"] if self.use_groups else []

    def to_dict(self) -> dict:
        return {"use_groups": self.use_groups, "use_depth": self.use_depth, "groups": self.groups}

    @classmethod
    def from_dict(cls, data: dict) -> FeatureBuilder:
        return cls(data["use_groups"], data["use_depth"], list(data["groups"]))


def _per_well_gamma(frame: pd.DataFrame) -> pd.Series:
    """Gamma ray scaled to each well's own 5th and 95th percentiles. Tools and calibrations vary
    between wells, so the same shale can read 80 API in one well and 120 in the next."""
    gr = frame["GR"].astype("float64")
    by_well = gr.groupby(frame["WELL"])
    low = by_well.transform(lambda s: s.quantile(0.05))
    high = by_well.transform(lambda s: s.quantile(0.95))
    return ((gr - low) / (high - low).where(high > low, 1.0)).astype("float32")
