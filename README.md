# Milling tool wear: from sensor signals to a tool-change decision

A one-day project that predicts flank wear on face-milling inserts from signals a machine
already produces. It then tests whether that prediction makes better **tool-change decisions**
than a fixed tool life.

Data: the public [NASA / UC Berkeley milling dataset](https://phm-datasets.s3.amazonaws.com/NASA/3.+Milling.zip).
It covers 15 inserts worn from new to dull in **cast iron** and steel, with spindle current, vibration and acoustic emission
recorded at 250 Hz, and flank wear (VB) measured between runs.

![Tool life used vs risk](reports/figures/04_decision_tradeoff.png)

## Results in four lines

| | Result |
|---|---|
| **Decision** | With zero inserts allowed past the 0.3 mm wear limit, a fixed tool life uses **44%** of each insert's life. A wear model that knows cutting time and cutting conditions uses **66%**, about 22 percentage points more, with no extra sensors. |
| **Sensors** | Adding spindle current and acoustic emission lowers the wear-estimate error by about 10% (0.087 to 0.078 mm). With only 15 inserts, that does not yet translate into safer decisions. |
| **Which sensor** | Spindle motor current, which the drive already measures, carries most of the information. Vibration made the model *worse*. |
| **Data quality** | Two corrupted recordings were found and removed. The DC current channel **saturates at 10 V** under heavy cuts and on worn inserts. |

All numbers come from **leave-one-tool-out** testing: the model is always graded on an insert it has never seen.

## How it is built

```
src/toolwear/
  data.py       download, load, clean (corrupted runs, interpolated wear for simulation)
  features.py   steady-state window detection + simple per-sensor statistics, "change since new" features
  model.py      gradient-boosted trees + leave-one-tool-out evaluation
  decision.py   tool-change policies (fixed tool life vs wear model) and their simulation
notebooks/
  tool_wear.ipynb        the full story with outputs; read this first
  build_notebook.py      source of the notebook (easier to review in git)
docs/
  summary_en.md          one-page summary for engineers and managers
  summary_sv.md          same summary in Swedish
reports/figures/         all figures used in the notebook and summaries
```

### Step by step

1. **Data quality first.** I scan every run for impossible values and wrong lengths. Two corrupted runs are dropped,
   along with one tool that has only a single, unworn measurement. Wear was not measured after every run, so the missing
   values are interpolated for the decision simulation only. They are never used as training labels.
2. **Features.** Each 36-second run is cut to its steady-state part, detected from the jump in spindle current when the insert enters the
   workpiece. Five statistics per sensor are computed on that part (mean, std, peak-to-peak, kurtosis, skewness), plus their
   change since the insert was new. Every feature is cheap enough to compute on the machine itself.
3. **Model.** A shallow gradient-boosted tree model (scikit-learn). Three input sets are compared: cutting time and conditions only
   (the baseline), sensors only, and both together. The sensor features were narrowed down from 30 candidates to 3, because with 144
   labelled runs more features led to overfitting.
4. **Decision.** Three tool-change policies are simulated over all 15 inserts:
   - a fixed tool life,
   - a rule that changes the insert when the time-based model's predicted wear reaches a threshold,
   - the same rule using the sensor-based model.
   
   Each policy has one setting that trades tool life used against inserts that ran past the limit. Comparing the curves shows what each
   policy actually buys.

### Limits

There are 15 inserts and one machine, and decision points are 3 to 6 minutes of cutting apart. Each policy's setting was
picked after seeing all 15 inserts, the same way for every policy. The direction of the results is credible, but the
exact percentages would need confirming on more tools.

## Run it

```bash
pip install -r requirements.txt
cd notebooks
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace tool_wear.ipynb   # downloads the data on first run, ~30 s
```

## Source

A. Agogino and K. Goebel (2007). *Milling Data Set*. NASA Prognostics Data Repository, NASA Ames Research Center.
