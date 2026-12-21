"""Wear model and the honest way to test it.

Testing rule: **leave one tool out**. Each of the 15 cases is one insert set
worn from new to dull. We train on 14 tools and predict every run of the 15th,
then repeat for all 15. The model never sees any run of the tool it is graded
on, which is what happens when a new insert goes into the machine. A random
row-level split would leak, because neighbouring runs of the same tool look
almost identical and the model would just memorise them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from .features import PROCESS_COLS, TIME_COLS

# The three sensor features kept after the comparison in notebook section 3.
# All are "change since the tool was new":
#   smcAC_std_delta       – growth in spindle-motor current swing (cutting force)
#   smcDC_mean_delta      – growth in average spindle power draw
#   AE_spindle_mean_delta – growth in acoustic emission energy at the spindle
SENSOR_FEATURES = ["smcAC_std_delta", "smcDC_mean_delta", "AE_spindle_mean_delta"]

FEATURE_SETS = {
    "Cutting time only (baseline)": TIME_COLS + PROCESS_COLS,
    "Sensors only": SENSOR_FEATURES + PROCESS_COLS,
    "Cutting time + sensors": TIME_COLS + PROCESS_COLS + SENSOR_FEATURES,
}


def make_model(seed: int = 0) -> GradientBoostingRegressor:
    """Small gradient-boosted tree ensemble.

    Shallow trees (depth 2) and a modest number of rounds, because there are only
    ~140 labelled runs. Trees cope with the different scales of the inputs and
    with the interaction between material and the sensor levels without manual
    normalisation.
    """
    return GradientBoostingRegressor(
        n_estimators=300, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=seed
    )


def leave_one_tool_out(feat: pd.DataFrame, cols: list[str], seed: int = 0) -> pd.Series:
    """Out-of-sample VB prediction for every run (also runs without a VB label)."""
    pred = pd.Series(index=feat.index, dtype=float, name="VB_pred")
    for case in sorted(feat["case"].unique()):
        train = feat[(feat["case"] != case) & feat["VB"].notna()]
        test = feat["case"] == case
        model = make_model(seed).fit(train[cols], train["VB"])
        pred[test] = model.predict(feat.loc[test, cols])
    return pred


def score(feat: pd.DataFrame, pred: pd.Series) -> dict[str, float]:
    """Error metrics on runs with a measured VB, in millimetres."""
    lab = feat["VB"].notna()
    err = (pred[lab] - feat.loc[lab, "VB"]).abs()
    near_limit = lab & feat["VB"].between(0.2, 0.45)
    return {
        "MAE [mm]": err.mean(),
        "Median abs error [mm]": err.median(),
        "MAE near limit, VB 0.2-0.45 [mm]": (pred[near_limit] - feat.loc[near_limit, "VB"]).abs().mean(),
    }


def fit_final(feat: pd.DataFrame, cols: list[str], seed: int = 0) -> GradientBoostingRegressor:
    lab = feat.dropna(subset=["VB"])
    return make_model(seed).fit(lab[cols], lab["VB"])
