"""Render the flight as a video/GIF:  python src/make_video.py --seed 1 --learner tabpfn_hist
Top view of the courtyard (wind strength as colour), the same figure-8 flown by the plain controller and by the TabPFN-in-the-loop drone."""
import argparse, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
sys.path.insert(0, os.path.dirname(__file__))
from sim import CourtyardWind
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--learner", default="tabpfn_hist")
ap.add_argument("--speed", type=int, default=2); ap.add_argument("--gif", action="store_true"); a = ap.parse_args()
os.makedirs("video", exist_ok=True)
B = np.load(f"results/traces/none_seed{a.seed}.npz"); L = np.load(f"results/traces/{a.learner}_seed{a.seed}.npz")
W = CourtyardWind(seed=a.seed)
gx, gy = np.meshgrid(np.linspace(-9, 9, 120), np.linspace(-6.5, 6.5, 90))
sp = np.array([[np.linalg.norm(W.update(0, np.array([x, y, 2.0]))[:2]) for x in gx[0]] for y in gy[:, 0]])
t = B["t"]; step = a.speed * 2           # traces are saved every 0.05 s
idx = np.arange(0, len(t), step)
eB, eL = np.linalg.norm(B["pos"] - B["ref"], axis=1), np.linalg.norm(L["pos"] - L["ref"], axis=1)
lapT = 16.0
fig = plt.figure(figsize=(9, 6.2), dpi=100, facecolor="#10161f")
ax = fig.add_axes([0.05, 0.33, 0.9, 0.62]); ax2 = fig.add_axes([0.08, 0.07, 0.87, 0.2])
for x in (ax, ax2): x.set_facecolor("#10161f"); x.tick_params(colors="#9fb0c3"); [s.set_color("#33415c") for s in x.spines.values()]
ax.imshow(sp, extent=(-9, 9, -6.5, 6.5), origin="lower", cmap="magma", alpha=0.85, vmin=0, vmax=8)
ax.plot(B["ref"][:, 0], B["ref"][:, 1], ":", color="white", lw=1, alpha=0.6)
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Tabby gets limbs: a drone learns the courtyard wind in flight with TabPFN", color="white", fontsize=12)
trB, = ax.plot([], [], color="#ff6b6b", lw=1.8, label="plain controller"); trL, = ax.plot([], [], color="#4ade80", lw=1.8, label="TabPFN in the loop")
dB, = ax.plot([], [], "o", color="#ff6b6b", ms=9); dL, = ax.plot([], [], "o", color="#4ade80", ms=9)
ax.legend(loc="upper right", facecolor="#10161f", labelcolor="white", edgecolor="#33415c")
ax2.plot(t, eB, color="#ff6b6b", lw=0.8, alpha=0.35); ax2.plot(t, eL, color="#4ade80", lw=0.8, alpha=0.35)
for k in range(1, 5): ax2.axvline(k * lapT, color="#33415c", lw=0.8)
cB, = ax2.plot([], [], color="#ff6b6b", lw=1.4); cL, = ax2.plot([], [], color="#4ade80", lw=1.4)
ax2.set_xlim(0, t[-1]); ax2.set_ylim(0, max(eB.max(), eL.max()) * 1.05); ax2.set_ylabel("tracking error (m)", color="#9fb0c3")
ax2.set_xlabel("time (s), lap lines every 16 s", color="#9fb0c3")
txt = ax.text(-8.7, 5.6, "", color="white", fontsize=11, va="top")
def draw(f):
    i = idx[f]; lo = max(0, i - int(10 / 0.05))
    trB.set_data(B["pos"][lo:i + 1, 0], B["pos"][lo:i + 1, 1]); trL.set_data(L["pos"][lo:i + 1, 0], L["pos"][lo:i + 1, 1])
    dB.set_data([B["pos"][i, 0]], [B["pos"][i, 1]]); dL.set_data([L["pos"][i, 0]], [L["pos"][i, 1]])
    cB.set_data(t[:i + 1], eB[:i + 1]); cL.set_data(t[:i + 1], eL[:i + 1])
    lap = int(t[i] // lapT) + 1
    txt.set_text(f"lap {lap}   error now: plain {eB[i]*100:.0f} cm | TabPFN {eL[i]*100:.0f} cm")
    return trB, trL, dB, dL, cB, cL, txt
ani = FuncAnimation(fig, draw, frames=len(idx), blit=False)
if a.gif:
    sub = FuncAnimation(fig, draw, frames=range(0, len(idx), 3), blit=False)
    sub.save("results/tabby_limbs.gif", writer=PillowWriter(fps=12), dpi=60)
else:
    ani.save("video/tabby_limbs.mp4", writer=FFMpegWriter(fps=20, bitrate=2500))
print("done")
