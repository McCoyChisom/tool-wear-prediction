"""Loading and cleaning the NASA / UC Berkeley milling dataset.

The dataset (Goebel & Agogino, NASA Ames Prognostics Data Repository) holds
167 milling runs from a Matsuura MC-510V machining center doing face milling
with KC710 inserts. Each run is 9000 samples (36 s at 250 Hz) from six sensors.
Flank wear VB [mm] was measured between some of the runs.

This module turns the MATLAB struct into:
  * ``runs``    – one row per run with the process metadata (pandas DataFrame)
  * ``signals`` – dict run_id -> {sensor_name: 1-D numpy array}
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

DATA_URL = "https://phm-datasets.s3.amazonaws.com/NASA/3.+Milling.zip"

SENSORS = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
SENSOR_LABELS = {
    "smcAC": "Spindle motor current (AC)",
    "smcDC": "Spindle motor current (DC)",
    "vib_table": "Vibration, table",
    "vib_spindle": "Vibration, spindle",
    "AE_table": "Acoustic emission, table",
    "AE_spindle": "Acoustic emission, spindle",
}
MATERIALS = {1: "cast iron", 2: "steel"}
SAMPLE_RATE_HZ = 250

# Data quality decisions (see notebook section 1 for the evidence):
#  - case 2 run 1 : every sensor channel contains values around 1e25 -> corrupted recording
#  - case 12 run 1: 15 360 samples instead of 9000 and 1e30-scale values -> corrupted recording
#  - case 6       : only one run, measured VB = 0, so it carries no wear information
CORRUPTED_RUNS = {(2, 1), (12, 1)}
DROPPED_CASES = {6}


def download(dest: Path) -> Path:
    """Download and unpack ``mill.mat`` into ``dest`` (skips if already present)."""
    dest = Path(dest)
    mat = dest / "mill.mat"
    if mat.exists():
        return mat
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(DATA_URL) as resp:
        outer = zipfile.ZipFile(io.BytesIO(resp.read()))
    inner_name = next(n for n in outer.namelist() if n.endswith("mill.zip"))
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    inner.extract("mill.mat", dest)
    return mat


def load_raw(mat_path: Path) -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]]]:
    """Read every run from the .mat file without any cleaning."""
    struct = scipy.io.loadmat(mat_path)["mill"][0]
    rows, signals = [], {}
    for idx, rec in enumerate(struct):
        meta = {k: float(rec[k].ravel()[0]) for k in ["case", "run", "VB", "time", "DOC", "feed", "material"]}
        meta["run_id"] = idx
        rows.append(meta)
        signals[idx] = {s: rec[s].ravel().astype(float) for s in SENSORS}
    runs = pd.DataFrame(rows).set_index("run_id")
    for col in ["case", "run", "material"]:
        runs[col] = runs[col].astype(int)
    runs = runs.rename(columns={"time": "cut_time_min", "DOC": "doc_mm", "feed": "feed_mm_rev"})
    return runs, signals


def clean(runs: pd.DataFrame, signals: dict) -> tuple[pd.DataFrame, dict]:
    """Drop corrupted runs / uninformative cases and add helper columns.

    Adds
      * ``material_name``
      * ``VB_interp`` – VB linearly interpolated over cutting time inside each case,
        so that runs without a measurement still get a best-estimate wear value.
        It is only used for the tool-change simulation, never as a training label.
    """
    keep = ~runs.apply(lambda r: (r["case"], r["run"]) in CORRUPTED_RUNS, axis=1)
    keep &= ~runs["case"].isin(DROPPED_CASES)
    runs = runs[keep].copy().sort_values(["case", "cut_time_min"])
    runs["material_name"] = runs["material"].map(MATERIALS)

    def _interp(g: pd.DataFrame) -> pd.Series:
        known = g.dropna(subset=["VB"])
        return pd.Series(np.interp(g["cut_time_min"], known["cut_time_min"], known["VB"]), index=g.index)

    runs["VB_interp"] = runs.groupby("case", group_keys=False).apply(_interp)
    signals = {i: signals[i] for i in runs.index}
    return runs, signals


def load(data_dir: Path | str = "data") -> tuple[pd.DataFrame, dict]:
    """Download if needed, load and clean. The usual entry point."""
    mat = download(Path(data_dir))
    return clean(*load_raw(mat))
