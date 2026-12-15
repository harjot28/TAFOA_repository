"""
Forecasting validation on REAL base-station traffic: Lehoczky et al., "Performance Management Counters from Live
5G, 4G and 2G Radio Access Network", Zenodo doi:10.5281/zenodo.17815388 (CC BY 4.0), Dataset_02 (LTE 1800 + NR 2100).
Site traffic (MB) = sum over sectors of DL+UL data volume, 4G + 5G, aggregated from 15-min records to hourly.
A site-hour is valid only if every sector has all 4 quarter-hours for both technologies; gaps of <= 2 h are linearly
interpolated; each site uses the first 720 h of its longest gap-free run (same length and split as the paper).
Split 0-503 train / 504-611 validation / 612-719 test; window 24 h -> 20 h; the same stacked LSTM (2x50, dropout 0.2).
Usage: python real_data_validation_slovak.py <folder that contains Dataset_02/Baseband_02/*.csv> [output folder]
"""
import os, sys, json, time
import numpy as np, pandas as pd
SEED, N, WIN, H, MAXGAP = 42, 720, 24, 20, 2
TRAIN_END, VAL_END = 504, 612
base = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "."; os.makedirs(out, exist_ok=True)
P = os.path.join(base, "Dataset_02", "Baseband_02")

def site_hourly(f, pre):
    df = pd.read_csv(f, parse_dates=["Timestamp"]); k = ["Base station", "Sector", "Timestamp"]
    q = df.groupby(k)[[pre + " data volume DL", pre + " data volume UL"]].max().sum(axis=1, min_count=1).rename("v").reset_index()
    q["h"] = q["Timestamp"].dt.floor("h")
    nsec = df.groupby("Base station")["Sector"].nunique()
    sec = q.groupby(["Base station", "h", "Sector"])["v"].agg(n=lambda x: x.notna().sum(), s="sum").reset_index()
    a = sec.groupby(["Base station", "h"]).agg(ok=("n", lambda x: (x == 4).all()), s=("s", "sum"), k=("n", "size")).reset_index()
    a = a[a.ok & (a.k == a["Base station"].map(nsec))]
    return a.pivot(index="h", columns="Base station", values="s")

lte = site_hourly(os.path.join(P, "Dataset_02_LTE_1800.csv"), "4G")
nr = site_hourly(os.path.join(P, "Dataset_02_NR_2100.csv"), "5G")
idx = pd.date_range("2025-02-07 19:00", "2025-05-05 07:00", freq="h")
S = lte.reindex(idx) + nr.reindex(idx)
raw_valid = S.notna(); S = S.interpolate(limit=MAXGAP, limit_area="inside")
series, names, n_interp = [], [], 0
for c in S.columns:
    v = S[c].notna().values; best = cur = e = 0
    for i, x in enumerate(v):
        cur = cur + 1 if x else 0
        if cur > best: best, e = cur, i
    if best >= N:
        s0 = e - best + 1; series.append(S[c].values[s0:s0 + N]); names.append(c)
        n_interp += int((~raw_valid[c].values[s0:s0 + N]).sum())
T = np.array(series); M = len(T)
print(f"sites used: {M}; interpolated hours: {n_interp} of {M*N} ({100*n_interp/(M*N):.2f}%)")
pd.DataFrame(T, index=names).to_csv(os.path.join(out, "real_site_hourly_MB.csv"))

mu = T[:, :TRAIN_END].mean(1, keepdims=True); sd = T[:, :TRAIN_END].std(1, keepdims=True) + 1e-9
Z = (T - mu) / sd
def seqs(lo, hi):
    X, Y, org = [], [], []
    for m in range(M):
        for t in range(max(lo, WIN), hi - H + 1):
            X.append(Z[m, t - WIN:t]); Y.append(Z[m, t:t + H]); org.append((m, t))
    return np.array(X)[..., None], np.array(Y), np.array(org)
Xtr, Ytr, _ = seqs(0, TRAIN_END); Xva, Yva, _ = seqs(TRAIN_END, VAL_END); Xte, Yte, org = seqs(VAL_END, N)
print("sequences train/val/test:", len(Xtr), len(Xva), len(Xte))
Yraw = np.array([T[m, t:t + H] for m, t in org])

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
def build(kind):
    L = layers.LSTM if kind == "lstm" else layers.GRU
    return keras.Sequential([layers.Input((WIN, 1)), L(50, return_sequences=True), layers.Dropout(0.2),
                             L(50), layers.Dropout(0.2), layers.Dense(H)])
def fit_predict(kind, seed):
    tf.random.set_seed(seed); np.random.seed(seed)
    model = build(kind); model.compile(keras.optimizers.Adam(1e-3), "mse"); t0 = time.time()
    hist = model.fit(Xtr, Ytr, validation_data=(Xva, Yva), batch_size=64, epochs=40, verbose=0,
                     callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    Pz = model.predict(Xte, verbose=0)
    return Pz * sd[org[:, 0]] + mu[org[:, 0]], dict(train_s=round(time.time() - t0, 1), epochs=len(hist.history["loss"]))

def metrics(Pm):
    e = Pm - Yraw
    return dict(MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()), WAPE_pct=100 * np.abs(e).sum() / np.abs(Yraw).sum(),
                sMAPE_pct=100 * np.mean(2 * np.abs(e) / (np.abs(Yraw) + np.abs(Pm) + 1e-9)),
                R2=1 - (e ** 2).sum() / ((Yraw - Yraw.mean()) ** 2).sum())
SEEDS = [42, 43, 44]
preds, info, rows = {}, {}, []
for kind, lab in (("lstm", "Stacked LSTM (proposed)"), ("gru", "GRU")):
    ms = []
    for sd_ in SEEDS:
        Pm, inf = fit_predict(kind, sd_); ms.append(metrics(Pm)); info[f"{lab}_seed{sd_}"] = inf
        if sd_ == SEEDS[0]: preds[lab] = Pm
        print(lab, sd_, inf, round(ms[-1]["MAE"], 1))
    df = pd.DataFrame(ms); r = df.mean().to_dict(); r["MAE_sd_over_seeds"] = df["MAE"].std(); r["model"] = lab; rows.append(r)
base_p = {"Previous-day persistence": np.array([T[m, t - 24:t - 24 + H] for m, t in org]),
          "7-day seasonal mean": np.array([np.mean([T[m, t - 24 * d:t - 24 * d + H] for d in range(1, 8)], axis=0) for m, t in org])}
for lab, Pm in base_p.items():
    preds[lab] = Pm; r = metrics(Pm); r["model"] = lab; r["MAE_sd_over_seeds"] = np.nan; rows.append(r)
res = pd.DataFrame(rows)[["model", "MAE", "MAE_sd_over_seeds", "RMSE", "WAPE_pct", "sMAPE_pct", "R2"]]
b = res.loc[res.model == "Previous-day persistence", "MAE"].iloc[0]
res["MAE_vs_persistence_pct"] = 100 * (res["MAE"] - b) / b
rng = np.random.default_rng(SEED)
a = np.abs(preds["Stacked LSTM (proposed)"] - Yraw).mean(1); g = np.abs(preds["GRU"] - Yraw).mean(1)
bs = [np.mean((a - g)[rng.integers(0, len(a), len(a))]) for _ in range(1000)]
res.to_csv(os.path.join(out, "real_data_results.csv"), index=False)
json.dump(dict(sites=M, interpolated_share_pct=100 * n_interp / (M * N), seq=[len(Xtr), len(Xva), len(Xte)], info=info,
               lstm_minus_gru_MAE_seed42=dict(est=float(np.mean(a - g)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))),
          open(os.path.join(out, "real_data_info.json"), "w"), indent=1)
print(res.round(3).to_string(index=False))
print("LSTM-GRU MAE (seed 42) bootstrap 95%:", round(np.mean(a - g), 2), np.percentile(bs, [2.5, 97.5]).round(2))
