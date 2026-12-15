import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""Metaheuristic hyperparameter tuning of the stacked LSTM: PSO, GA, ABC and multi-objective PSO (LSTM-MOPSO).
Same search space and same evaluation budget (12 fitness evaluations) for every algorithm.
Search objective: validation MSE of a short training run on subsampled data. Final model: full training (40 epochs, patience 5)."""
import os, sys, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
sys.argv = ["forecast.py", "base", "none"]
exec(open(os.path.join(ROOT, "code", "forecast.py")).read().split("if STAGE in")[0])
LO = np.array([16, 0.0, -4.0]); HI = np.array([96, 0.4, -2.0])
Xs, Ys = Xtr[::4], Ytr[::4]; Xv, Yv = Xva[::3], Yva[::3]
cache = {}
def fit_s(x):
    key = tuple(np.round(x, 6))
    if key in cache: return cache[key]
    units, drop, lr = int(round(x[0])), float(x[1]), float(10 ** x[2])
    m = build("lstm", units=units, drop=drop, lr=lr)
    h = m.fit(Xs, Ys, validation_data=(Xv, Yv), epochs=5, batch_size=64, verbose=0)
    r = (float(min(h.history["val_loss"])), m.count_params()); cache[key] = r; return r
POP, ITERS = 4, 2          # 4 initial + 2*4 = 12 evaluations
log = {}
def pso(rng):
    P = rng.uniform(LO, HI, (POP, 3)); V = np.zeros_like(P); f = np.array([fit_s(x)[0] for x in P]); pb, pf = P.copy(), f.copy(); g = pb[pf.argmin()].copy(); gf = pf.min()
    for _ in range(ITERS):
        r1, r2 = rng.random(P.shape), rng.random(P.shape); V = 0.7 * V + 1.5 * r1 * (pb - P) + 1.5 * r2 * (g - P); P = np.clip(P + V, LO, HI)
        f = np.array([fit_s(x)[0] for x in P]); i = f < pf; pb[i] = P[i]; pf[i] = f[i]
        if pf.min() < gf: gf = pf.min(); g = pb[pf.argmin()].copy()
    return g
def ga(rng):
    P = rng.uniform(LO, HI, (POP, 3)); f = np.array([fit_s(x)[0] for x in P])
    for _ in range(ITERS):
        def tour():
            a, b = rng.integers(0, POP, 2); return P[a] if f[a] < f[b] else P[b]
        C = []
        for _ in range(POP):
            p1, p2 = tour(), tour(); w = rng.random(3); ch = w * p1 + (1 - w) * p2          # arithmetic crossover
            mut = rng.random(3) < 0.3; ch = np.where(mut, ch + rng.normal(0, 0.1, 3) * (HI - LO), ch); C.append(np.clip(ch, LO, HI))
        C = np.array(C); fc = np.array([fit_s(x)[0] for x in C]); A = np.vstack([P, C]); fa = np.concatenate([f, fc]); k = np.argsort(fa)[:POP]; P, f = A[k], fa[k]   # elitist survivor selection
    return P[f.argmin()]
def abc(rng):
    P = rng.uniform(LO, HI, (POP, 3)); f = np.array([fit_s(x)[0] for x in P]); tri = np.zeros(POP)
    for _ in range(ITERS):
        for i in range(POP):                                                                  # employed bees
            j = rng.choice([a for a in range(POP) if a != i]); d = rng.integers(0, 3); v = P[i].copy(); v[d] = np.clip(v[d] + rng.uniform(-1, 1) * (P[i, d] - P[j, d]), LO[d], HI[d])
            fv = fit_s(v)[0]
            if fv < f[i]: P[i], f[i], tri[i] = v, fv, 0
            else: tri[i] += 1
    return P[f.argmin()]
def mopso(rng):
    """two objectives to minimise: validation MSE and parameter count (a proxy for training/inference cost)."""
    P = rng.uniform(LO, HI, (POP, 3)); V = np.zeros_like(P); P0 = P.copy(); obj = np.array([fit_s(x) for x in P], float); arch = [(P[i].copy(), obj[i].copy()) for i in range(POP)]
    def nd(a):
        out = []
        for x, o in a:
            if not any((o2 <= o).all() and (o2 < o).any() for _, o2 in a): out.append((x, o))
        return out
    arch = nd(arch)
    for _ in range(ITERS):
        for i in range(POP):
            lead = arch[rng.integers(0, len(arch))][0]; r1, r2 = rng.random(3), rng.random(3)
            V[i] = 0.7 * V[i] + 1.5 * r2 * (lead - P[i]) + 0.5 * r1 * (P0[i] - P[i]); P[i] = np.clip(P[i] + V[i], LO, HI)
            o = np.array(fit_s(P[i]), float); arch = nd(arch + [(P[i].copy(), o)])
    O = np.array([o for _, o in arch]); Z = (O - O.min(0)) / (np.ptp(O, 0) + 1e-12)          # knee: minimum normalised distance to the ideal point
    k = int(np.argmin((Z ** 2).sum(1))); log["mopso_front"] = [[float(o[0]), int(o[1])] for _, o in arch]; return arch[k][0]
res = {}
for name, fn in (("pso", pso), ("ga", ga), ("abc", abc), ("mopso", mopso)):
    t0 = time.time(); n0 = len(cache); x = fn(np.random.default_rng(c.SEED)); st = time.time() - t0
    res[name] = dict(units=int(round(x[0])), dropout=float(x[1]), lr=float(10 ** x[2]), search_s=st, evals=len(cache) - n0)
    print(name, res[name], flush=True)
    b = res[name]; m, tt, ep, vl = fit("lstm", units=b["units"], drop=b["dropout"], lr=b["lr"])
    p = m.predict(Xte, batch_size=512, verbose=0); pr = np.maximum(0, denorm(p, ote))
    save_stage(f"{name}_lstm", pr, dict(train_s=tt, epochs=ep, val_mse=vl, params=m.count_params(), **b))
    e = pr - Yte_mb; res[name].update(final_train_s=tt, epochs=ep, val_mse=vl, params=m.count_params(), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())))
    print(name, "MAE", res[name]["MAE"], flush=True)
    json.dump(dict(res=res, log=log), open(f"{OUT}/tuning_results.json", "w"), indent=1)
