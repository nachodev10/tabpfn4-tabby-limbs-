"""Tables + plots from results/closed_loop_*.csv and results/offline_models.csv."""
import glob, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
NAMES = {"nowind": "(reference: no wind at all)", "none": "No learning (plain controller)", "dob": "Disturbance observer",
         "ridge": "Ridge (linear)", "lgbm": "LightGBM", "lgbm_hist": "LightGBM + last residual",
         "tabpfn_v2": "TabPFN (local, open weights)", "tabpfn_hist": "TabPFN + last residual (local)"}
ORDER = ["none", "dob", "ridge", "lgbm", "lgbm_hist", "tabpfn_v2", "tabpfn_hist", "nowind"]
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("results/closed_loop_*.csv"))]).drop_duplicates(["seed", "method", "lap"])
d["cm"] = d.rmse * 100
tab = d.pivot_table(index="method", columns="lap", values="cm", aggfunc="mean").reindex(ORDER).dropna(how="all")
tab["laps 3-5"] = d[d.lap >= 3].groupby("method").cm.mean()
wins = d[d.lap >= 3].groupby(["method", "seed"]).cm.mean().unstack()
tab["seeds"] = d.groupby("method").seed.nunique()
tab["ms / query"] = d[d.lap == 1].groupby("method").pred_ms.mean()
tab.index = [NAMES[i] for i in tab.index]
tab.columns = [f"lap {c}" if isinstance(c, (int, np.integer)) else c for c in tab.columns]
os.makedirs("results", exist_ok=True)
tab.round(1).to_csv("results/summary_closed_loop.csv")
open("results/summary_closed_loop.md", "w").write(tab.round(1).to_markdown())
print(tab.round(1).to_string())
base = wins.loc["dob"]
for m in ["lgbm", "lgbm_hist", "tabpfn_v2", "tabpfn_hist"]:
    if m in wins.index: print(m, "vs DOB laps3-5 per seed:", (wins.loc[m] - base).round(1).to_dict())
fig, ax = plt.subplots(figsize=(7.5, 4.4))
col = {"none": "#d9534f", "dob": "#f0ad4e", "ridge": "#999999", "lgbm": "#5bc0de", "lgbm_hist": "#337ab7", "tabpfn_v2": "#5cb85c", "tabpfn_hist": "#1b7a3a", "nowind": "#000000"}
for m in ORDER:
    s = d[d.method == m].groupby("lap").cm.agg(["mean", "std", "count"])
    if len(s) == 0: continue
    ax.plot(s.index, s["mean"], marker="o", label=NAMES[m], color=col[m], ls="--" if m == "nowind" else "-")
ax.set_xlabel("lap (16 s each)"); ax.set_ylabel("tracking error RMSE (cm), mean over wind maps"); ax.set_yscale("log")
from matplotlib.ticker import ScalarFormatter, NullFormatter
ax.set_yticks([3, 5, 10, 20, 40]); ax.yaxis.set_major_formatter(ScalarFormatter()); ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_xticks(range(1, 6))
ax.set_title("A drone that learns its courtyard's wind lap by lap"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("results/learning_curve.png", dpi=150)
if os.path.exists("results/offline_models.csv"):
    o = pd.read_csv("results/offline_models.csv").groupby(["model", "n_train"])[["r2", "mae"]].mean().unstack()
    o.columns = [f"{a} @ {b} rows" for a, b in o.columns]
    o.round(3).to_csv("results/summary_offline.csv"); open("results/summary_offline.md", "w").write(o.round(3).to_markdown()); print(o.round(3).to_string())
