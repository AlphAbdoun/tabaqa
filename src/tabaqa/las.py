"""LAS 2.0 reading: curve names mapped to the model's, units checked and converted, depth resampled."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import lasio
import numpy as np
import pandas as pd

from tabaqa.data import LABEL

# Mnemonics seen in the wild for each curve the models read, most common first.
ALIASES: dict[str, tuple[str, ...]] = {
    "GR": ("GR", "GRC", "GR_EDTC", "GRD", "ECGR", "HGR"),
    "RHOB": ("RHOB", "RHOZ", "DEN", "ZDEN", "RHO8", "DENS"),
    "NPHI": ("NPHI", "TNPH", "NPOR", "CNC", "NPHI_LS", "CNCF", "NEU"),
    "DTC": ("DTC", "DT", "DTCO", "AC", "DT24", "DTLN"),
    "PEF": ("PEF", "PE", "PEFZ", "PEF8"),
    "CALI": ("CALI", "CAL", "HCAL", "C1", "CALS", "DCAL"),
    "RDEP": ("RDEP", "RT", "ILD", "LLD", "RD", "AT90", "RLA5", "RILD"),
    "RMED": ("RMED", "ILM", "LLS", "RM", "AT30", "RLA3", "RILM"),
    "SP": ("SP", "SPBR"),
    "BS": ("BS", "BIT"),
    "DRHO": ("DRHO", "DCOR", "HDRA", "DRH"),
    "ROP": ("ROP", "ROP5"),
    "Z_LOC": ("Z_LOC",),
    LABEL: (LABEL,),
}
# Vertical depth below sea level, when the file gives it under another name: Z_LOC is its negative.
VERTICAL = ("TVDSS", "TVD_SS", "TVDSD")
TARGET_STEP = 0.152
FEET = 0.3048
MAX_SAMPLES = 400_000


class LasError(ValueError):
    pass


@dataclass
class WellLog:
    name: str
    frame: pd.DataFrame
    found: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def has_labels(self) -> bool:
        return LABEL in self.frame and self.frame[LABEL].notna().any()


def _match(mnemonics: list[str]) -> dict[str, str]:
    """Model curve name to the mnemonic used in the file, first alias that is present."""
    upper = {m.upper(): m for m in mnemonics}
    found = {}
    for curve, aliases in ALIASES.items():
        for alias in aliases:
            if alias in upper:
                found[curve] = upper[alias]
                break
    return found


def _convert(curve: str, values: pd.Series, unit: str, notes: list[str]) -> pd.Series:
    """Bring a curve to the units the models were trained on. Units in LAS headers are often
    blank or wrong, so the values themselves decide when the header does not."""
    unit = (unit or "").lower().replace(" ", "")
    median = float(values.median()) if values.notna().any() else np.nan
    if curve == "NPHI" and (unit in {"%", "pu", "percent", "p.u."} or median > 1.5):
        notes.append("NPHI read as percent and divided by 100")
        return values / 100
    if curve == "RHOB" and (unit in {"kg/m3", "kg/m^3"} or median > 100):
        notes.append("RHOB read as kg/m3 and converted to g/cm3")
        return values / 1000
    if curve == "DTC" and (unit in {"us/m", "usec/m"} or median > 300):
        notes.append("DTC read as us/m and converted to us/ft")
        return values * FEET
    return values


def read_las(source: bytes | str) -> WellLog:
    try:
        text = source.decode("utf-8", errors="replace") if isinstance(source, bytes) else source
        las = lasio.read(io.StringIO(text), ignore_header_errors=True)
    except Exception as error:
        raise LasError(f"not a readable LAS file: {error}") from error
    if len(las.index) == 0:
        raise LasError("the file has no data rows")
    if len(las.index) > MAX_SAMPLES:
        raise LasError(f"the file has {len(las.index)} depth samples, more than {MAX_SAMPLES}")

    notes: list[str] = []
    name = str(las.well.WELL.value).strip() if "WELL" in las.well and las.well.WELL.value else "unnamed well"
    depth = np.asarray(las.index, dtype=np.float64)
    index_unit = (las.curves[0].unit or "").lower()
    if index_unit in {"f", "ft", "feet", "foot"}:
        depth = depth * FEET
        notes.append("depth converted from feet to metres")

    mnemonics = [c.mnemonic for c in las.curves[1:]]
    found = _match(mnemonics)
    if "GR" not in found:
        raise LasError("no gamma ray curve found; looked for " + ", ".join(ALIASES["GR"]))

    units = {c.mnemonic: c.unit for c in las.curves}
    frame = pd.DataFrame({"DEPTH_MD": depth})
    for curve, mnemonic in found.items():
        values = pd.Series(np.asarray(las[mnemonic], dtype=np.float64))
        frame[curve] = values if curve == LABEL else _convert(curve, values, units.get(mnemonic, ""), notes)
    if "Z_LOC" not in found:
        upper = {m.upper(): m for m in mnemonics}
        vertical = next((upper[v] for v in VERTICAL if v in upper), None)
        if vertical is not None:
            frame["Z_LOC"] = -np.asarray(las[vertical], dtype=np.float64)
            found["Z_LOC"] = vertical
        else:
            notes.append("no vertical depth in the file; models use measured depth only")
    frame = frame.dropna(subset=["DEPTH_MD"]).sort_values("DEPTH_MD").drop_duplicates("DEPTH_MD")
    frame = _resample(frame, notes)
    frame.insert(0, "WELL", name)
    missing = [c for c in ("RHOB", "NPHI", "DTC", "PEF") if c not in found]
    if missing:
        notes.append("not in the file: " + ", ".join(missing))
    return WellLog(name, frame.reset_index(drop=True), found, notes)


def _resample(frame: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    """Models were trained at 0.152 m spacing; windows and filters assume it, so other spacings
    are interpolated onto that grid. Labels take the nearest sample instead of being blended."""
    steps = np.diff(frame["DEPTH_MD"].to_numpy())
    if len(steps) == 0:
        return frame
    step = float(np.median(steps))
    if abs(step - TARGET_STEP) / TARGET_STEP < 0.2:
        return frame
    grid = np.arange(frame["DEPTH_MD"].iloc[0], frame["DEPTH_MD"].iloc[-1] + 1e-9, TARGET_STEP)
    out = pd.DataFrame({"DEPTH_MD": grid})
    source = frame["DEPTH_MD"].to_numpy()
    for column in frame.columns.drop("DEPTH_MD"):
        values = frame[column].to_numpy(np.float64)
        known = ~np.isnan(values)
        if column == LABEL:
            nearest = np.clip(np.searchsorted(source, grid), 0, len(source) - 1)
            out[column] = values[nearest]
        elif known.sum() >= 2:
            interpolated = np.interp(grid, source[known], values[known])
            gap = np.interp(grid, source, (~known).astype(float)) > 0
            out[column] = np.where(gap, np.nan, interpolated)
        else:
            out[column] = np.nan
    notes.append(f"resampled from {step:.3f} m to {TARGET_STEP} m spacing")
    return out


def write_las(log: WellLog, predictions: pd.DataFrame) -> str:
    """The well's curves plus the predicted lithology code, its name index and the confidence."""
    las = lasio.LASFile()
    las.well["WELL"].value = log.name
    las.append_curve("DEPT", log.frame["DEPTH_MD"].to_numpy(), unit="m")
    for curve in log.found:
        if curve in log.frame:
            las.append_curve(curve, log.frame[curve].to_numpy(), descr="input curve")
    las.append_curve(
        "LITH_CODE", predictions["code"].to_numpy(dtype=float), descr="predicted FORCE 2020 lithology code"
    )
    las.append_curve("LITH_CLASS", predictions["class"].to_numpy(dtype=float), descr="predicted class index")
    las.append_curve("LITH_CONF", predictions["confidence"].to_numpy(), unit="v/v", descr="calibrated confidence")
    out = io.StringIO()
    las.write(out, version=2.0)
    return out.getvalue()
