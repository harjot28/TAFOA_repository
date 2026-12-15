"""Regenerates Figure 6 (actual vs forecast, three sites) and Figure 7 (forecast error distribution)
from the saved test-set forecasts in results/. Output: figures/*.png at 300 dpi (print quality)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as c
R = os.path.join(ROOT, "results"); F = os.path.join(ROOT, "figures")
Y = np.load(os.path.join(R, "Y_base.npy")); org = np.load(os.path.join(R, "origins_base.npy"))
P = {k: np.load(os.path.join(R, f"pred_base_{k}.npy")) for k in ("lstm", "gru", "persistence")}
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.25})

# Figure 6: three test sites, three consecutive 20-hour forecast windows (origins 612, 632, 652)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for a, site in zip(ax, (3, 17, 41)):
    hrs, act, fl, fp = [], [], [], []
    for o in (612, 632, 652):
        i = int(np.where((org[:, 0] == site) & (org[:, 1] == o))[0][0])
        hrs += list(range(o, o + c.H)); act += list(Y[i]); fl += list(P["lstm"][i]); fp += list(P["persistence"][i])
    a.plot(hrs, act, "k", lw=2, label="Actual"); a.plot(hrs, fl, color="#1f77b4", lw=1.8, label="LSTM forecast")
    a.plot(hrs, fp, "--", color="#d62728", lw=1.4, label="Previous-day persistence")
    a.set_title(f"Site {site}"); a.set_xlabel("Hour index (test period)")
ax[0].set_ylabel("Traffic (MB per hour)"); ax[0].legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(F, "Figure6_Forecast_vs_Actual.png"), dpi=300); plt.close(fig)

# Figure 7: forecast error distribution (forecast minus actual)
fig, a = plt.subplots(figsize=(6.2, 3.8))
for k, lab, col in (("lstm", "LSTM", "#1f77b4"), ("gru", "GRU", "#2ca02c"), ("persistence", "Persistence", "#d62728")):
    a.hist((P[k] - Y).ravel(), bins=80, range=(-800, 800), density=True, histtype="step", lw=1.8, color=col, label=lab)
a.set_xlabel("Forecast error, forecast minus actual (MB per hour)"); a.set_ylabel("Density"); a.legend(frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(F, "Figure7_Error_Distribution.png"), dpi=300); plt.close(fig)
print("figures written")
