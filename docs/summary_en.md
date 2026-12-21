# Can we change milling inserts later without more failures?

*One-page summary for production engineers, NC programmers and managers*

## The problem
Today, inserts are typically changed after a fixed number of parts. That number has to protect against the
fastest-wearing insert, so most inserts are scrapped with useful life left in them.

## What I did
I used a public dataset with 15 face-milling inserts in cast iron and steel, each run from new until worn. Spindle current,
vibration and acoustic emission were recorded, and flank wear was measured under a microscope. I built a model that
estimates wear, always testing it on an insert it had never seen. Then I simulated three ways of deciding when to change the
insert.

## What I found

| Tool-change rule | Tool life used | Inserts past the 0.3 mm wear limit |
|---|---|---|
| Fixed tool life (today's practice) | 44% | 0 of 15 |
| Wear model using cutting time and cutting data | **66%** | 0 of 15 |
| Wear model also using spindle current and acoustic emission | 54% | 0 of 15 |

1. **The biggest gain needs no new hardware.** Accounting for the cutting conditions of each operation, instead of using one
   conservative tool life, used 22 percentage points more of each insert with no extra failures.
2. **Spindle current is the useful sensor.** It is already available from the spindle drive. Vibration sensors added nothing.
3. **Sensors make the wear estimate about 10% more accurate**, but 15 inserts are not enough to prove they make safer decisions.
4. **Check the data before trusting it.** Two recordings were corrupted, and the spindle current channel saturated on the heaviest
   cuts. In a plant, that is a sensor-range setting to fix, not a modelling problem.

## What I would do on a real line
1. Log spindle current per part from the drive and link it to the tool-change log.
2. Run the model in *shadow mode*. It only advises, and the existing counter decides, until a few hundred inserts have been seen.
3. Introduce condition-aware tool life first. Then add the sensor model as an early warning for inserts that wear abnormally fast.
4. Follow up with inserts per 1000 parts and with scrap and rework caused by tool wear.

*Limits: one machine, 15 inserts, lab cutting conditions. The percentages show a direction and need confirming on production data.*
