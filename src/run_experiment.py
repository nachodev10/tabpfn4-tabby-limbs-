"""Closed-loop experiment:  python src/run_experiment.py --methods none dob ridge lgbm tabpfn_v2 --seeds 0 1 2 3 4"""
import argparse, json, os, sys, time, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore")
from sim import CourtyardWind, Figure8, run_episode
from models import REGISTRY


class NoWind:
    def update(self, t, pos): return np.zeros(3)

ap = argparse.ArgumentParser()
ap.add_argument("--methods", nargs="+", default=["none", "dob", "ridge", "lgbm", "tabpfn_v2"])
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
ap.add_argument("--laps", type=int, default=5)
ap.add_argument("--strength", type=float, default=7.0)
ap.add_argument("--out", default="results/closed_loop.csv")
a = ap.parse_args()
os.makedirs("results/traces", exist_ok=True)
done = pd.read_csv(a.out) if os.path.exists(a.out) else pd.DataFrame()
rows = []
for seed in a.seeds:
    traj = Figure8()
    for m in a.methods + ["nowind"]:
        if len(done) and ((done.seed == seed) & (done.method == m)).any(): continue
        if m == "nowind": wind, pred = NoWind(), None
        else:
            wind = CourtyardWind(seed=seed, strength=a.strength); pred = None if m == "none" else REGISTRY[m]()
        t0 = time.time()
        r = run_episode(pred, wind, traj, laps=a.laps, seed=seed)
        L = int(round(r["lap_T"] / 0.01))
        for lap in range(a.laps):
            e = r["err"][lap * L:(lap + 1) * L]
            rows.append(dict(seed=seed, method=m, lap=lap + 1, rmse=float(np.sqrt((e ** 2).mean())), max_err=float(e.max()),
                             wall_s=time.time() - t0, fit_s=r["fit_time"], pred_ms=1000 * r["pred_time"] / max(r["n_pred"], 1)))
        np.savez_compressed(f"results/traces/{m}_seed{seed}.npz", t=r["t"][::5], pos=r["pos"][::5], ref=r["ref"][::5], ff=r["ff"][::5], wind=r["wind"][::5])
        print(seed, m, [round(x["rmse"], 3) for x in rows[-a.laps:]], f"{time.time()-t0:.0f}s", flush=True)
        pd.concat([done, pd.DataFrame(rows)]).to_csv(a.out, index=False)
