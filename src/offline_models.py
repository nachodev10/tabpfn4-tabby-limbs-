"""Offline check: how well does each model predict the wind residual from a short flight log?
Fly the plain controller for 5 laps (no feed-forward), train on the first N rows, score on laps 3-5.
Includes TabPFN-4 (and 3.5) through the Prior Labs API. Needs TABPFN_TOKEN for the API rows."""
import os, sys, time, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__)); warnings.filterwarnings("ignore")
from sim import CourtyardWind, Figure8, run_episode
from models import Ridge, LGBM, TabPFNLocal
from sklearn.metrics import r2_score, mean_absolute_error

class ApiModel:
    def __init__(self, path, name): self.path, self.name = path, name
    def fit(self, X, Y, t): self.X, self.Y = X, Y
    def predict(self, Xq, last=None):
        from tabpfn_client import TabPFNRegressor
        out = []
        for j in range(3):
            m = TabPFNRegressor(model_path=self.path); m.fit(self.X, self.Y[:, j]); out.append(m.predict(Xq))
        return np.stack(out, 1)

SIZES = [60, 200]
out = "results/offline_models.csv"
rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
done = {(r["seed"], r["model"], r["n_train"]) for r in rows}
use_api = bool(os.environ.get("TABPFN_TOKEN")) or "--api" in sys.argv
for seed in range(5):
    r = run_episode(None, CourtyardWind(seed=seed), Figure8(), laps=5, seed=seed)
    X, Y = r["X"], r["Y"]; per_lap = len(X) // 5
    Xte, Yte = X[2 * per_lap:], Y[2 * per_lap:]
    models = [Ridge(), LGBM(), TabPFNLocal("v2")] + ([ApiModel("v4_default", "TabPFN-4 (API)"), ApiModel("v3.5_default", "TabPFN-3.5 (API)")] if use_api else [])
    for n in SIZES:
        for m in models:
            if (seed, m.name, n) in done: continue
            t0 = time.time(); m.fit(X[:n], Y[:n], None); P = m.predict(Xte); dt = time.time() - t0
            rows.append(dict(seed=seed, model=m.name, n_train=n, r2=float(np.mean([r2_score(Yte[:, j], P[:, j]) for j in range(3)])),
                             mae=float(np.mean([mean_absolute_error(Yte[:, j], P[:, j]) for j in range(3)])), seconds=dt))
            print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(out, index=False)
