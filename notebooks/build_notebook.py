"""Generates notebooks/tool_wear.ipynb from the cells below.

Keeping the notebook source in a .py file makes it easy to review in git.
Run:  python notebooks/build_notebook.py && jupyter nbconvert --execute --inplace notebooks/tool_wear.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Predicting milling tool wear and deciding when to change the insert

**Question.** Can signals the machine already produces tell us how worn a milling insert is,
and can that estimate make better tool-change decisions than a fixed tool life?

**Why it matters.** In high-volume machining, such as engine blocks, tools are usually changed
after a fixed number of parts. That number has to be set for the *worst* insert, so most
inserts are thrown away with life left in them. If one insert wears unusually fast, it can still
fail before the counter runs out. A wear estimate per insert could recover tool life
and catch the outliers.

**Data.** NASA / UC Berkeley milling dataset (Goebel & Agogino). Face milling on a Matsuura
MC-510V, KC710 inserts, **cast iron** and stainless steel, 2 depths of cut × 2 feeds, each
condition run twice with fresh inserts. Six sensors at 250 Hz, and flank wear **VB** measured under a
microscope between runs.

**The notebook in five steps**
1. Load the data and check its quality
2. Turn each 36-second run into a few numbers (features)
3. Train a wear model and test it on tools it has never seen
4. Turn wear estimates into a tool-change rule and compare it with a fixed tool life
5. Conclusions, limits, and what I would do next on a real line
""")

code(r"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from toolwear import data, features as F, model as M, decision as D

FIG = Path("../reports/figures"); FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})
pd.set_option("display.precision", 3)
MAT_COLORS = {1: "#4C72B0", 2: "#DD8452"}
""")

md(r"""
## 1. Load the data and check its quality

The raw file is a MATLAB struct with 167 runs. Before modelling anything, I check what is
actually in it. On a real line, this is the same as asking "is the sensor even connected?"
""")

code(r"""
mat = data.download(Path("../data"))
raw_runs, raw_signals = data.load_raw(mat)
print(f"{len(raw_runs)} runs, {raw_runs['case'].nunique()} cases (tools)")

# Any absurd values or unexpected lengths?
for i, sig in raw_signals.items():
    worst = max(np.abs(sig[s]).max() for s in data.SENSORS)
    lengths = {len(sig[s]) for s in data.SENSORS}
    if worst > 1e3 or lengths != {9000}:
        r = raw_runs.loc[i]
        print(f"run_id {i}: case {r.case} run {r.run}  max |value| = {worst:.1e}  lengths = {lengths}")
""")

md(r"""
Two recordings are corrupted. One has values up to 10³⁴ where the sensors normally read a few volts. The other is 15 360 samples long instead of 9000 and has values in the thousands. Case 6 contains
a single run with VB = 0, so it says nothing about wear. I drop all three. Flank wear was not measured after every run, so 20 runs have no
VB label. I keep them, because they still matter for the tool-change simulation, but I never use them as
training targets.
""")

code(r"""
runs, signals = data.clean(raw_runs, raw_signals)
print(f"After cleaning: {len(runs)} runs, {runs['case'].nunique()} tools, "
      f"{runs['VB'].notna().sum()} with measured wear")
runs.groupby("case").agg(material=("material_name", "first"), depth_of_cut_mm=("doc_mm", "first"),
                         feed_mm_rev=("feed_mm_rev", "first"), runs=("run", "size"),
                         cutting_time_min=("cut_time_min", "max"), final_VB_mm=("VB", "max"))
""")

code(r"""
fig, ax = plt.subplots(figsize=(8, 4.2))
for case, g in runs.groupby("case"):
    g = g.dropna(subset=["VB"])
    ax.plot(g["cut_time_min"], g["VB"], "o-", ms=3, lw=1.2, color=MAT_COLORS[g["material"].iloc[0]], alpha=0.85)
ax.axhline(D.VB_LIMIT_MM, color="k", ls="--", lw=1)
ax.text(1, D.VB_LIMIT_MM + 0.02, "end-of-life limit VB = 0.3 mm (ISO 8688-1)", fontsize=9)
ax.set(xlabel="Cutting time [min]", ylabel="Flank wear VB [mm]", title="Wear curves of the 15 tools",
       ylim=(0, 1.0))
ax.plot([], [], "o-", color=MAT_COLORS[1], label="cast iron"); ax.plot([], [], "o-", color=MAT_COLORS[2], label="steel")
ax.legend(); fig.tight_layout(); fig.savefig(FIG / "01_wear_curves.png", dpi=150)
""")

md(r"""
**What this shows.** Tool life varies enormously. In steel, inserts reach the limit after 4–15 minutes.
In cast iron it takes 20–60 minutes. Cutting conditions explain much of that, but even two inserts run
under *identical* conditions can differ a lot: tools 8 and 14 (steel, same depth and feed) reached the limit after 6 and 11 minutes.
That spread is exactly why a fixed tool life has to be conservative.
""")

md(r"""
## 2. From 36 seconds of signals to a handful of numbers

Each run shows the cutter spinning in air, entering the workpiece, and then cutting at steady state. I detect the
entry from the jump in DC spindle current and keep only the steady-state part, so that runs are comparable.
""")

code(r"""
example = runs[(runs["case"] == 4)].index[[0, -1]]
fig, axes = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
t = np.arange(9000) / data.SAMPLE_RATE_HZ
for ax, s in zip(axes, ["smcDC", "smcAC", "AE_spindle"]):
    for i, c in zip(example, ["#55A868", "#C44E52"]):
        ax.plot(t, signals[i][s], lw=0.4, color=c, label=f"VB = {runs.loc[i, 'VB']:.2f} mm")
    win = F.steady_window(signals[example[0]]["smcDC"])
    ax.axvspan(win.start / data.SAMPLE_RATE_HZ, 36, color="grey", alpha=0.12)
    ax.set_ylabel(data.SENSOR_LABELS[s], fontsize=8)
axes[0].legend(loc="lower right", fontsize=8); axes[0].set_title("Same tool, new (green) vs worn (red). Shaded: steady-state window")
axes[-1].set_xlabel("Time within run [s]"); fig.tight_layout(); fig.savefig(FIG / "02_signals_new_vs_worn.png", dpi=150)
""")

md(r"""
A worn insert needs more force to cut. You can see it directly: the DC current level rises from about 5.5 V to about 9.5 V and the
AC current swing grows. For each sensor I compute five simple statistics over the window: mean, standard deviation, peak-to-peak,
kurtosis and skewness. I also compute each one's **change since the tool was new** (the `_delta` features). In a plant that is cheap to get: log the
signals on the first part after every tool change and use them as that insert's fingerprint.

While doing this I found a second data quality problem worth knowing about:
""")

code(r"""
feat = F.build_feature_table(runs, signals)
feat["clipped"] = feat["smcDC_clip_frac"] > 0.5
print("Share of runs where the DC current sits at the 10 V rail for more than half the cut:")
(feat.assign(material=feat["material"].map(data.MATERIALS))
     .groupby(["material", "doc_mm", "feed_mm_rev"])["clipped"].agg(["mean", "size"])
     .rename(columns={"mean": "share clipped", "size": "runs"}))
""")

md(r"""
**The DC current channel saturates at 10 V.** On the heaviest cut (1.5 mm depth, 0.5 mm/rev feed) it is at the rail in most runs,
sometimes even with a new insert, and on other conditions it hits the rail once the insert is badly worn. When that happens, the
channel cannot report any further wear, which happens on exactly the inserts we care most about. The AC current channel does not clip. I keep the
share of clipped samples as a feature, because clipping is itself a sign of high load. On a real line this is the kind of
thing to fix at the source (sensor range or amplifier gain) rather than in software.
""")

md(r"""
## 3. Wear model, tested on tools it has never seen

**Testing rule: leave one tool out.** I train on 14 tools, predict every run of the 15th, and repeat 15 times.
A random split of rows would be misleading, because neighbouring runs of the same tool are nearly identical and the
model would just memorise them.

**Baseline first.** Before adding sensors, how far do you get with information the machine
already has: cutting time on this insert, depth of cut, feed and material? Any sensor model has to beat that.

The model is a small gradient-boosted tree ensemble (scikit-learn), kept deliberately shallow because there are only
144 labelled runs.
""")

code(r"""
# Which sensor family carries the information? Each row: cutting data + cutting time + that family's
# "change since new" features.
fam = {"Spindle current (AC + DC)": ["smcAC", "smcDC"], "Acoustic emission": ["AE_table", "AE_spindle"],
       "Vibration": ["vib_table", "vib_spindle"]}
rows = []
base_cols = F.TIME_COLS + F.PROCESS_COLS
rows.append({"Inputs": "Cutting time + cutting data only", **M.score(feat, M.leave_one_tool_out(feat, base_cols))})
for name, sens in fam.items():
    cols = base_cols + [c for c in F.sensor_cols(feat, sens) if c.endswith("_delta")]
    rows.append({"Inputs": f"  + {name}", **M.score(feat, M.leave_one_tool_out(feat, cols))})
all_delta = base_cols + [c for c in feat.columns if c.endswith("_delta")]
rows.append({"Inputs": "  + all 6 sensors (18 features)", **M.score(feat, M.leave_one_tool_out(feat, all_delta))})
rows.append({"Inputs": "  + 3 selected sensor features", **M.score(feat, M.leave_one_tool_out(feat, M.FEATURE_SETS["Cutting time + sensors"]))})
family_table = pd.DataFrame(rows).set_index("Inputs")
family_table
""")

md(r"""
**What this shows**
* The cutting-time baseline is already decent: it is off by about 0.09 mm on average, against wear values up to 1.5 mm.
* **Spindle current is the sensor that matters.** It is the only family that improves on the baseline, if only slightly. Current is
  also something the spindle drive already measures, so it needs no retrofit. Vibration *hurts*: with only 15 tools, its noisy features let the
  model overfit.
* Using all sensors is no better than current alone. More data channels do not automatically help.
* The final model keeps three features: AC current swing, DC current level and spindle acoustic emission, each as change
  since new. These are the three with the strongest rank correlation to wear among the "change since new" features of each sensor type.
  The model cuts the average error by about 10% against the baseline (0.078 mm against 0.087 mm). This choice was made while looking at the same 15 tools,
  so treat the 10% as optimistic.

I also checked the model with a different random seed for the tree ensemble, and the ranking did not change.
""")

code(r"""
pred = {name: M.leave_one_tool_out(feat, cols) for name, cols in M.FEATURE_SETS.items()}
score_table = pd.DataFrame({n: M.score(feat, p) for n, p in pred.items()}).T
score_table
""")

code(r"""
show = [3, 11, 13, 7]   # two cast iron, two steel
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
for ax, case in zip(axes, show):
    g = feat[feat["case"] == case].sort_values("cut_time_min")
    ax.plot(g["cut_time_min"], g["VB"], "ko", ms=4, label="measured")
    ax.plot(g["cut_time_min"], pred["Cutting time only (baseline)"][g.index], "--", color="grey", label="time-only model")
    ax.plot(g["cut_time_min"], pred["Cutting time + sensors"][g.index], "-", color="#C44E52", lw=1.8, label="time + sensors")
    ax.axhline(D.VB_LIMIT_MM, color="k", ls=":", lw=1)
    ax.set(title=f"Tool {case} ({g['material'].map(data.MATERIALS).iloc[0]})", xlabel="Cutting time [min]")
axes[0].set_ylabel("VB [mm]"); axes[0].legend(fontsize=8); fig.suptitle("Predictions on tools the model never saw", y=1.02)
fig.tight_layout(); fig.savefig(FIG / "03_predictions_unseen_tools.png", dpi=150, bbox_inches="tight")
""")

md(r"""
## 4. From wear estimate to a tool-change decision

A wear number on its own doesn't help an operator. The real question is: **change the insert now, or run another part?**
I simulate three policies on all 15 tools, still leaving one tool out:

| Policy | Rule | Knob |
|---|---|---|
| Fixed tool life (today's practice) | change after *k* × the shortest tool life seen for this material | *k* |
| Time-based wear model | change when predicted VB ≥ threshold | threshold |
| Sensor-based wear model | same, using time + sensors | threshold |

Each knob trades **tool life used** (higher is cheaper) against **tools that ran past the 0.3 mm limit** (lower is
safer). Decisions happen only between runs, because that is when you can actually swap an insert.
""")

code(r"""
sweeps = {
    "Fixed tool life": D.sweep(D.fixed_life_policy, np.round(np.arange(0.3, 2.51, 0.05), 2), feat),
    "Time-based wear model": D.sweep(D.model_policy, np.round(np.arange(0.06, 0.40, 0.01), 2), feat, pred["Cutting time only (baseline)"]),
    "Sensor-based wear model": D.sweep(D.model_policy, np.round(np.arange(0.06, 0.40, 0.01), 2), feat, pred["Cutting time + sensors"]),
}
colors = {"Fixed tool life": "grey", "Time-based wear model": "#4C72B0", "Sensor-based wear model": "#C44E52"}

fig, ax = plt.subplots(figsize=(7, 4.3))
best = {}
for name, s in sweeps.items():
    # best tool life achievable for each number of overruns
    front = s.groupby("tools_overrun")["mean_life_used"].max()
    ax.step(front.index, front.values * 100, where="post", color=colors[name], lw=2, label=name, marker="o", ms=4)
    best[name] = s[s["tools_overrun"] == 0].sort_values("mean_life_used").iloc[-1]
ax.set(xlabel="Tools that ran past the wear limit (out of 15)", ylabel="Average tool life used [%]",
       title="Tool life used vs. risk, all 15 tools left out one at a time", xlim=(-0.3, 8.3), ylim=(0, 100))
ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(FIG / "04_decision_tradeoff.png", dpi=150)

summary = pd.DataFrame(best).T[["knob", "mean_life_used", "tools_overrun"]]
summary.columns = ["setting", "avg. tool life used", "tools past limit"]
summary
""")

md(r"""
**What this shows**
* **With zero tools allowed past the limit**, a fixed tool life uses only about **44%** of each insert's life. It has
  to protect the fastest-wearing insert of each material.
* The **time-based wear model** uses about **66%** with the same zero overruns. It works because it accounts for the cutting
  conditions of each job. That is an increase of about 22 percentage points, without a single extra sensor.
* The **sensor-based model** estimates wear more accurately (section 3), but at the zero-overrun point it lands at
  about **54%**. With only 15 tools and coarse decision points it is held back by one steel insert (tool 13), whose wear it underestimated
  late in life. If you accept one or two overruns, for example with a second check before the critical cut, the sensor model
  gets the most life out of the inserts.

**The honest conclusion: the biggest, cheapest win here is not the sensors. It is replacing a single conservative tool life
with a condition-aware wear estimate.** Sensors improve the estimate, but 15 tools are not enough to prove they make a
safer decision. This is a statement about the evidence, not about sensors in general.

A caveat on method: the operating point (threshold or *k*) is picked after seeing all 15 tools, the same way
for every policy. On a real line you would set it on one batch of tools and confirm it on the next.
""")

md(r"""
## 5. Conclusions, limits, and next steps on a real line

**Findings**
1. Data checks paid off. There were two corrupted recordings, and the DC current sensor clips at 10 V on the most worn inserts.
2. Spindle motor current, which the machine already measures, carries most of the wear information. Vibration added nothing here.
3. A model that knows cutting time and conditions would let inserts run about 22 percentage points longer than a fixed tool life,
   with no extra failures on this data.
4. Adding sensors lowers wear-estimation error by about 10%. Proving that it improves decisions needs more tools.

**Limits.** There are only 15 tools and one machine, and the decision points are coarse (3–6 minutes of cutting
apart). Wear was only measured offline. The cutting conditions are lab settings, not a production cycle.

**What I would do next on a production line**
* Log spindle current from the drive for every part and link it to the tool-change log. No new hardware is needed.
* Run the model in *shadow mode*. It only advises, while the existing tool-life counter stays in charge, until it has seen a few
  hundred inserts.
* Start with condition-aware tool life per operation, which is the low-risk win, and add the sensor model as an early warning for
  inserts that wear abnormally fast.
* Measure the effect in money and in parts: inserts used per 1000 parts, and scrap or rework caused by worn tools.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, Path(__file__).with_name("tool_wear.ipynb"))
print("wrote notebooks/tool_wear.ipynb")
