"""Turn each 36-second run into one row of numbers a model can learn from.

Every run has three phases: the tool is spinning in air, the tool enters the
workpiece, and the tool cuts at steady state. Only the steady-state part tells us
about wear under comparable conditions, so we find the entry point from the DC
spindle current (which jumps when the cutter engages) and keep what follows.

For each sensor in that window we compute a handful of simple, explainable
statistics. They are the kind of numbers a machine's controller or a cheap edge
device could compute on line, which matters if this is ever to run in a plant.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .data import SENSORS

DC_CLIP_V = 9.99           # the DC current channel saturates at 10 V under high load
ENTRY_THRESHOLD = 1.0      # DC current rise [V] above idle level that marks tool entry
SETTLE_SAMPLES = 2500      # 10 s at 250 Hz: let the current settle after entry


def steady_window(dc_current: np.ndarray) -> slice:
    """Return the steady-state cutting window of a run, detected from DC current."""
    idle = np.median(dc_current[:300])
    engaged = np.flatnonzero(dc_current > idle + ENTRY_THRESHOLD)
    entry = int(engaged[0]) if engaged.size else 0
    start = min(entry + SETTLE_SAMPLES, len(dc_current) - 2000)
    return slice(start, len(dc_current))


def signal_stats(x: np.ndarray, prefix: str) -> dict[str, float]:
    p1, p99 = np.percentile(x, [1, 99])
    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_std": float(np.std(x)),
        f"{prefix}_p2p": float(p99 - p1),          # robust peak-to-peak
        # Kurtosis/skew are undefined for a flat signal (see DC current clipping below) -> 0.
        f"{prefix}_kurt": float(np.nan_to_num(stats.kurtosis(x))),  # spikiness, e.g. chipping
        f"{prefix}_skew": float(np.nan_to_num(stats.skew(x))),
    }


def run_features(sig: dict[str, np.ndarray]) -> dict[str, float]:
    win = steady_window(sig["smcDC"])
    feats: dict[str, float] = {}
    for s in SENSORS:
        feats.update(signal_stats(sig[s][win], s))
    # Share of the window where the DC current sits at the 10 V rail. The channel
    # saturates on the heaviest cut even with a new insert, and on worn inserts at
    # other conditions. Clipping marks high load, and it means the DC channel stops
    # tracking wear on exactly the tools we care most about.
    feats["smcDC_clip_frac"] = float(np.mean(sig["smcDC"][win] >= DC_CLIP_V))
    return feats


def build_feature_table(runs: pd.DataFrame, signals: dict) -> pd.DataFrame:
    """One row per run: process settings + sensor statistics + change since new tool.

    The ``*_delta`` columns subtract the value measured on the first run of the
    same tool (the "new tool fingerprint"). In a plant this is easy to record:
    log the signals on the first part after every tool change.
    """
    feat = pd.DataFrame({i: run_features(signals[i]) for i in runs.index}).T
    sensor_cols = list(feat.columns)
    feat = runs[["case", "run", "cut_time_min", "doc_mm", "feed_mm_rev", "material", "VB", "VB_interp"]].join(feat)

    first = feat.sort_values("cut_time_min").groupby("case")[sensor_cols].transform("first")
    for c in sensor_cols:
        if c.endswith(("_mean", "_std", "_p2p")):
            feat[c + "_delta"] = feat[c] - first.loc[feat.index, c]
    return feat


# Column groups used to compare models in the notebook.
PROCESS_COLS = ["doc_mm", "feed_mm_rev", "material"]
TIME_COLS = ["cut_time_min"]


def sensor_cols(feat: pd.DataFrame, sensors: list[str] | None = None) -> list[str]:
    sensors = sensors or SENSORS
    return [c for c in feat.columns if any(c.startswith(s + "_") for s in sensors)]
