"""From a wear estimate to a tool-change decision.

A wear number on its own does not help an operator. The question on the shop
floor is: *do I change this insert now, or run another part?* Changing too
early throws away paid-for tool life. Changing too late risks bad surface
finish, out-of-tolerance parts, or a broken insert damaging the workpiece.

We compare three policies, each with one knob that trades those two risks:

1. **Fixed tool life**: change after a set cutting time. This is the usual
   practice. The time is ``k`` x the shortest tool life seen so far for the
   same material, and ``k`` is the knob.
2. **Time-based wear model**: change when the model built from cutting time and
   cutting data predicts VB above a threshold. The threshold is the knob.
3. **Sensor-based wear model**: as 2, but the model also listens to the spindle
   current and acoustic emission.

Decisions are only made between runs (a run stands in for one part), because
that is when an operator or the machine could actually swap the insert.
Every number is computed leave-one-tool-out, as in ``model.py``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ISO 8688-1 (tool life testing in milling) uses an average flank wear of
# VB = 0.3 mm as the standard end-of-life criterion.
VB_LIMIT_MM = 0.3


def time_to_limit(case_runs: pd.DataFrame, limit: float = VB_LIMIT_MM) -> float:
    """Cutting time [min] at which the (interpolated) wear curve first reaches ``limit``."""
    g = case_runs.sort_values("cut_time_min")
    t, vb = g["cut_time_min"].to_numpy(), g["VB_interp"].to_numpy()
    above = np.flatnonzero(vb >= limit)
    if above.size == 0:
        return np.inf
    k = above[0]
    if k == 0:
        return float(t[0])
    return float(np.interp(limit, [vb[k - 1], vb[k]], [t[k - 1], t[k]]))


def _outcome(change_time: float, t_limit: float) -> dict[str, float]:
    return {
        "change_time": change_time,
        "t_limit": t_limit,
        "life_used": change_time / t_limit,
        "overrun": change_time > t_limit + 1e-9,
    }


def model_policy(feat: pd.DataFrame, pred: pd.Series, threshold: float) -> pd.DataFrame:
    """Change after the first run whose predicted VB reaches ``threshold``."""
    out = {}
    for case, g in feat.groupby("case"):
        g = g.sort_values("cut_time_min")
        p = pred[g.index].to_numpy()
        hit = np.flatnonzero(p >= threshold)
        idx = hit[0] if hit.size else len(g) - 1  # never triggered: ran to the end
        out[case] = _outcome(float(g["cut_time_min"].iloc[idx]), time_to_limit(g))
    return pd.DataFrame(out).T


def fixed_life_policy(feat: pd.DataFrame, k: float) -> pd.DataFrame:
    """Change after ``k`` x the shortest same-material tool life among the other tools."""
    lives = {c: time_to_limit(g) for c, g in feat.groupby("case")}
    material = feat.groupby("case")["material"].first()
    out = {}
    for case, g in feat.groupby("case"):
        others = [lives[c] for c in lives if c != case and material[c] == material[case]]
        budget = k * min(others)
        times = g["cut_time_min"].sort_values().to_numpy()
        ok = times[times <= budget]
        change = float(ok[-1]) if ok.size else float(times[0])
        out[case] = _outcome(change, lives[case])
    return pd.DataFrame(out).T


def summarise(outcomes: pd.DataFrame) -> dict[str, float]:
    safe = outcomes[~outcomes["overrun"].astype(bool)]
    return {
        "tools_overrun": int(outcomes["overrun"].sum()),
        "overrun_rate": float(outcomes["overrun"].mean()),
        "mean_life_used": float(outcomes["life_used"].clip(upper=1.0).mean()),
        "mean_life_used_safe_tools": float(safe["life_used"].mean()) if len(safe) else np.nan,
    }


def sweep(policy, knob_values, *args) -> pd.DataFrame:
    rows = []
    for v in knob_values:
        s = summarise(policy(*args, v))
        s["knob"] = v
        rows.append(s)
    return pd.DataFrame(rows)
