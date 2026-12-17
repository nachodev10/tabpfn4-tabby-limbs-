# Tabby gets limbs: a courtyard drone that learns the wind while it flies

*Advent of TabPFN-4, Door 17: "Give Tabby Limbs".*

Up in the workshop, Pine has spent sixteen days teaching Tabby to read tables. Today Pine hands Tabby a body: four small rotors, an IMU and a delivery basket. The job sounds easy. Fly a figure-8 around a hotel courtyard, past the pool and the palm trees, and drop towels at the right sun loungers.

The courtyard has other plans. Gusts spill out of the gaps between buildings, and every courtyard blows differently. Nobody gives Tabby a wind map. Tabby has to work it out in the air, from its own flight log, one lap at a time.

![The drone flying the figure-8. Red: plain controller. Green: TabPFN in the loop.](results/tabby_limbs.gif)

*Red: the plain controller, pushed off course every time it crosses a gust. Green: the same drone with TabPFN in the loop. The background shows the hidden wind jets. The drone never sees them.*

## What happens in the loop

1. **Fly.** A simulated quadrotor ([RotorPy](https://github.com/spencerfolk/rotorpy), AscTec "Hummingbird" model, geometric SE(3) controller) tracks a 12 m × 7 m figure-8. Each lap takes 16 s.
2. **Feel.** Every 0.1 s (10 Hz) the drone compares the acceleration it commanded with the one it got. The gap is the **residual**: wind, plus everything else the controller gets wrong. It logs one row: position, velocity → residual (x, y, z).
3. **Learn.** Every 3 s, TabPFN is fit again on the whole log so far (capped at 600 rows: the newest half plus a random half of the older ones). No training loop and no tuning. The log *is* the training set.
4. **Act.** At each step TabPFN predicts the residual at the drone's current state, and the controller subtracts it from its acceleration command (feed-forward `x_ddot_cmd − d_hat`). So TabPFN's prediction moves the rotors ten times a second.

TabPFN runs **locally on the CPU** with open weights (TabPFN v2, one estimator). There's no GPU and no network call in the control loop.

## Results: 5 courtyards (random wind maps), 5 laps each

Tracking error is RMSE in cm, averaged over the 5 wind maps. Lower is better.

| Method | lap 1 | lap 2 | lap 3 | lap 4 | lap 5 | **laps 3–5** | ms / query |
|:--|--:|--:|--:|--:|--:|--:|--:|
| No learning (plain controller) | 33.0 | 34.4 | 34.4 | 34.4 | 34.4 | **34.4** | – |
| Disturbance observer (classic) | 9.3 | 8.9 | 8.9 | 8.9 | 8.9 | **8.9** | 0.2 |
| Ridge (linear) | 44.5 | 13.1 | 12.0 | 11.8 | 11.8 | **11.9** | 0.6 |
| LightGBM | 28.7 | 6.6 | 3.9 | 3.4 | 3.4 | **3.6** | 3.1 |
| LightGBM + last residual | 24.4 | 4.7 | 3.4 | 3.3 | 3.2 | **3.3** | 3.5 |
| TabPFN (local, open weights) | 27.7 | 6.3 | 3.6 | 3.2 | 3.2 | **3.3** | 90 |
| TabPFN + last residual (local) | 23.5 | 5.0 | 3.4 | 3.2 | 3.1 | **3.2** | 225 |
| *(reference: same drone, no wind at all)* | 16.1 | 17.0 | 17.0 | 17.0 | 17.0 | *17.0* | – |

![Tracking error per lap](results/learning_curve.png)

### What this shows

- **Learning the courtyard's wind cuts the error about 10×**, from 34 cm to about 3 cm by lap 3. LightGBM and TabPFN beat the disturbance observer in all 5 courtyards, by 3–7 cm.
- **The learned drone flies better than the same drone with *no wind at all*** (3 cm vs 17 cm). That's not magic. The residual also holds the controller's own lag on the tight turns of the figure-8, which is the same every lap, so the model learns that too.
- **The classic disturbance observer is a strong baseline.** It's already at 9 cm in lap 1, with no learning at all. The learners need one lap of data before they pass it.
- **LightGBM keeps up with TabPFN in the closed loop.** By laps 3–5 the two are within 0.1–0.3 cm. TabPFN is slightly ahead in the plain version (6.3 vs 6.6 cm at lap 2, 3.6 vs 3.9 at lap 3). With the "last residual" feature, LightGBM is slightly ahead at lap 2 (4.7 vs 5.0). We call it a tie, and we say so.
- **Where TabPFN clearly earns its place is with very little data and on prediction quality** (next section).

### How well does each model predict the wind? (offline check)

We flew the plain controller for 5 laps in each courtyard, trained on the first *N* log rows and scored on laps 3–5. Values are means over the 5 courtyards, with R² averaged over the x/y/z residual.

| Model | R² @ 60 rows (6 s of flight) | R² @ 200 rows (20 s) | MAE @ 200 rows (m/s²) |
|:--|--:|--:|--:|
| Ridge (linear) | −4.72 | 0.723 | 0.374 |
| LightGBM | 0.067 | 0.940 | 0.126 |
| TabPFN v2 (local CPU) | 0.191 | 0.955 | 0.106 |
| TabPFN-3.5 (Prior Labs API) | −0.107 | 0.956 | 0.103 |
| **TabPFN-4 (Prior Labs API)** | **0.211** | **0.958** | **0.103** |

With 200 rows, TabPFN-4 predicts the wind best, with 18% lower error than LightGBM. With only 60 rows (six seconds of flight) every model struggles, but TabPFN-4 and TabPFN v2 still get some useful signal where LightGBM barely gets any.

## Honest limitations

- **It's a simulator.** The wind is a steady breeze plus four smooth, static jets, and the drone's velocity is measured with only 1 cm/s of noise. Real gusts are messier, and real IMUs are noisier. We didn't fly hardware.
- **Speed.** On 2 CPU cores, one TabPFN query takes 90–225 ms, and each 3 s refit takes longer. That's slower than the 100 ms control period, so the simulator waits for the model. To run this on a real drone you'd move the refit off the flight computer (or use a GPU or the API) and keep only the fast prediction on board, or predict a small grid of future states once per refit. LightGBM runs at 3 ms.
- **TabPFN-3.5 / TabPFN-4 local weights.** The closed loop uses open TabPFN v2 weights. TabPFN-3.5 and TabPFN-4 ran through the Prior Labs API, in the offline comparison only.

## Why a courtyard drone?

Resort and hotel deliveries (towels to the pool, drinks to a cabana, a forgotten charger to room 214) are one of the most believable early jobs for small drones. The hard part isn't the route. It's the local wind that every courtyard makes. A drone that **builds its own wind map in flight, in under a minute, with no training run**, is the kind of thing a tabular foundation model makes cheap: the log is the dataset, and TabPFN is the model, ready on the first call.

## Run it

```bash
./run_all.sh                        # closed-loop flights (local TabPFN on CPU, ~40 min on 2 cores), plots, GIF and video
TABPFN_TOKEN=... ./run_all.sh       # also the TabPFN-4 / TabPFN-3.5 API rows of the offline table (a few thousand tokens)
```

| File | What it does |
|:--|:--|
| `src/sim.py` | courtyard wind field, figure-8, RotorPy loop with residual logging and feed-forward |
| `src/models.py` | disturbance observer, ridge, LightGBM, local TabPFN (and "+ last residual" variants) |
| `src/run_experiment.py` | closed-loop flights → `results/closed_loop_*.csv` |
| `src/offline_models.py` | offline prediction check, including TabPFN-4 / 3.5 via API → `results/offline_models.csv` |
| `src/analyze.py` | tables (`results/summary_*.md`) and `results/learning_curve.png` |
| `src/make_video.py` | GIF / MP4 of one flight |

License: Apache 2.0.
