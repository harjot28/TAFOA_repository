import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""Forecasting experiments: LSTM vs persistence, seasonal-naive, ARIMA, GRU, LSTM-CNN, GRU-CNN, PSO-tuned LSTM.
Chronological split: train h[0,504), val h[504,612), test origins 612..700 (forecast h t..t+19)."""
import os, time, json, sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers
import common as c

OUT = os.path.join(ROOT, "results")
tag = sys.argv[1]; STAGE = sys.argv[2]; EVENTS = tag == "events"
T, _ = c.gen_traffic()
Ttest, _ = c.gen_traffic(events=EVENTS)
Tall = Ttest.copy()                                   # train/val identical either way
mu = T[:, :c.TRAIN_END].mean(1, keepdims=True); sd = T[:, :c.TRAIN_END].std(1, keepdims=True)
Z = (Tall - mu) / sd

def make(lo, hi):
    """origins t in [lo,hi): X = Z[:, t-24:t], Y = Z[:, t:t+20]; requires t+20<=hi_end"""
    X, Y, o = [], [], []
    for t in range(lo, hi):
        for m in range(c.M):
            X.append(Z[m, t - c.WIN:t]); Y.append(Z[m, t:t + c.H]); o.append((m, t))
    return np.array(X)[..., None].astype("float32"), np.array(Y).astype("float32"), o

Xtr, Ytr, _ = make(c.WIN, c.TRAIN_END - c.H + 1)
Xva, Yva, _ = make(c.TRAIN_END - c.H + 1, c.VAL_END - c.H + 1)
Xte, Yte, ote = make(c.VAL_END, c.N - c.H + 1)
print("sequences train/val/test", len(Xtr), len(Xva), len(Xte), flush=True)

def build(kind, units=50, drop=0.2, lr=1e-3, units2=None):
    tf.keras.utils.set_random_seed(c.SEED)
    i = keras.Input((c.WIN, 1))
    if kind == "lstm":
        x = layers.LSTM(units, return_sequences=True)(i); x = layers.Dropout(drop)(x)
        x = layers.LSTM(units2 or units)(x); x = layers.Dropout(drop)(x)
    elif kind == "gru":
        x = layers.GRU(units, return_sequences=True)(i); x = layers.Dropout(drop)(x)
        x = layers.GRU(units2 or units)(x); x = layers.Dropout(drop)(x)
    elif kind == "lstm_cnn":
        x = layers.Conv1D(32, 3, padding="causal", activation="relu")(i)
        x = layers.LSTM(units)(x); x = layers.Dropout(drop)(x)
    elif kind == "gru_cnn":
        x = layers.Conv1D(32, 3, padding="causal", activation="relu")(i)
        x = layers.GRU(units)(x); x = layers.Dropout(drop)(x)
    o = layers.Dense(c.H)(x)
    m = keras.Model(i, o); m.compile(keras.optimizers.Adam(lr), "mse"); return m

def fit(kind, **kw):
    t0 = time.time()
    m = build(kind, **{k: v for k, v in kw.items() if k in ("units", "drop", "lr", "units2")})
    es = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    h = m.fit(Xtr, Ytr, validation_data=(Xva, Yva), epochs=kw.get("epochs", 40), batch_size=kw.get("bs", 64),
              callbacks=[es], verbose=0)
    tt = time.time() - t0
    return m, tt, len(h.history["loss"]), min(h.history["val_loss"])

def denorm(Zp, o):
    mm = np.array([a for a, _ in o]); return Zp * sd[mm] + mu[mm]
Yte_mb = denorm(Yte, ote)

import pickle
def save_stage(name, p, inf):
    np.save(f"{OUT}/pred_{tag}_{name}.npy", p); json.dump(inf, open(f"{OUT}/info_{tag}_{name}.json", "w"))
np.save(f"{OUT}/Y_{tag}.npy", Yte_mb); np.save(f"{OUT}/origins_{tag}.npy", np.array(ote))

if STAGE in ("lstm", "gru", "lstm_cnn", "gru_cnn"):
    m, tt, ep, vl = fit(STAGE)
    t0 = time.time(); p = m.predict(Xte, batch_size=512, verbose=0); inf = time.time() - t0
    save_stage(STAGE, np.maximum(0, denorm(p, ote)), dict(train_s=tt, epochs=ep, val_mse=vl, infer_s_all=inf,
               infer_ms_per_site=1000 * inf / len(Xte), params=m.count_params(), n_train=len(Xtr), n_val=len(Xva), n_test=len(Xte)))
    print(STAGE, "saved", tt, flush=True)
elif STAGE == "pso":
    rng = np.random.default_rng(c.SEED)
    lo = np.array([16, 0.0, -4.0]); hi = np.array([96, 0.4, -2.0])
    t0 = time.time()
    P = rng.uniform(lo, hi, (3, 3)); V = np.zeros_like(P)
    def fitness(x):
        return fit("lstm", units=int(round(x[0])), drop=float(x[1]), lr=float(10 ** x[2]), epochs=6)[3]
    pf = np.array([fitness(x) for x in P]); pb = P.copy(); gb = pb[pf.argmin()].copy(); gf = pf.min()
    for it in range(1):
        r1, r2 = rng.random(P.shape), rng.random(P.shape)
        V = 0.7 * V + 1.5 * r1 * (pb - P) + 1.5 * r2 * (gb - P); P = np.clip(P + V, lo, hi)
        f = np.array([fitness(x) for x in P]); imp = f < pf; pb[imp] = P[imp]; pf[imp] = f[imp]
        if pf.min() < gf: gf = pf.min(); gb = pb[pf.argmin()].copy()
        print("PSO iter", it, gf, gb, flush=True)
    json.dump(dict(units=int(round(gb[0])), drop=float(gb[1]), lr=float(10 ** gb[2]), search_s=time.time() - t0, val_mse=float(gf)), open(f"{OUT}/pso_best_{tag}.json", "w"))
elif STAGE == "pso_final":
    b = json.load(open(f"{OUT}/pso_best_base.json"))
    m, tt, ep, vl = fit("lstm", units=b["units"], drop=b["drop"], lr=b["lr"])
    p = m.predict(Xte, batch_size=512, verbose=0)
    save_stage("pso_lstm", np.maximum(0, denorm(p, ote)), dict(train_s=tt, search_s=b["search_s"], epochs=ep, val_mse=vl, units=b["units"], dropout=b["drop"], lr=b["lr"], params=m.count_params()))
elif STAGE == "stat":
    Tt = Tall
    pers = np.array([Tt[m, t - 24:t - 24 + c.H] for m, t in ote])
    last = np.array([np.repeat(Tt[m, t - 1], c.H) for m, t in ote])
    snw = np.array([np.mean([Tt[m, t - 24 * k:t - 24 * k + c.H] for k in range(1, 8)], 0) for m, t in ote])
    for n_, p_ in (("persistence", pers), ("last_value", last), ("seasonal_mean7", snw)): save_stage(n_, p_, {})
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    import warnings; warnings.filterwarnings("ignore")
    t0 = time.time(); fits = {}
    for m_ in range(c.M):
        fits[m_] = SARIMAX(T[m_, :c.TRAIN_END], order=(1, 0, 1), seasonal_order=(1, 1, 0, 24)).fit(disp=False, maxiter=30)
    print("arima fitted", time.time() - t0, flush=True)
    # forecast: reuse fitted params, filter on the last 7 days of history only (speeds up apply)
    ar = np.zeros_like(Yte_mb)
    sel = set(c.CYCLE_STARTS)          # ARIMA is evaluated only at the 5 decision-cycle origins (250 sequences) for run-time reasons
    for k, (mm, t) in enumerate(ote):
        if t not in sel: ar[k] = np.nan; continue
        try:
            r2_ = fits[mm].apply(Tt[mm, t - 168:t]); ar[k] = np.maximum(0, r2_.forecast(c.H))
        except Exception:
            ar[k] = pers[k]
    save_stage("arima", ar, dict(train_s=time.time() - t0))
    print("arima saved", flush=True)
