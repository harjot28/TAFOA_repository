import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""Per-site SARIMA(1,0,1)(1,1,0)_24 fitted once on training hours; forecasts at the 5 decision-cycle origins (memory-light)."""
import sys, time, numpy as np, warnings, json, gc; warnings.filterwarnings("ignore")
from statsmodels.tsa.statespace.sarimax import SARIMAX
import common as c
tag = sys.argv[1]; OUT = os.path.join(ROOT, "results")
T, _ = c.gen_traffic(); Tt, _ = c.gen_traffic(events=(tag == "events"))
origins = np.load(f"{OUT}/origins_{tag}.npy"); sel = set(c.CYCLE_STARTS)
pers = np.load(f"{OUT}/pred_{tag}_persistence.npy")
ar = np.full(pers.shape, np.nan); t0 = time.time()
params = {}
for m in range(c.M):
    r = SARIMAX(T[m, :c.TRAIN_END], order=(1, 0, 1), seasonal_order=(1, 1, 0, 24)).fit(disp=False, maxiter=30)
    params[m] = r.params.copy(); del r; gc.collect()
for k, (m, t) in enumerate(origins):
    if t not in sel: continue
    mod = SARIMAX(Tt[m, t - 168:t], order=(1, 0, 1), seasonal_order=(1, 1, 0, 24))
    try: ar[k] = np.maximum(0, mod.smooth(params[m]).forecast(c.H))
    except Exception: ar[k] = pers[k]
np.save(f"{OUT}/pred_{tag}_arima.npy", ar); json.dump(dict(train_s=time.time() - t0), open(f"{OUT}/info_{tag}_arima.json", "w"))
print("done", time.time() - t0, np.isnan(ar).sum())
