import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import os
"""Dispatch simulation: hourly power balance, SOC dynamics, DG limits, absolute fuel budget identical across methods."""
import time, sys, json
import numpy as np, pandas as pd
import common as c

OUT = os.path.join(ROOT, "results")
REPL = 30

def forecast_for(F, t0):
    i = (t0 - c.VAL_END) * c.M
    return F[i:i + c.M]

def metrics(env, res, Pl):
    Eun = res["E_unserved"].sum(); El = res["E_load"].sum()
    fuel = res["fuel"].sum()
    cost = fuel * c.PRICE_FUEL + res["E_grid"].sum() * c.PRICE_GRID + res["E_bdis"].sum() * c.BATT_COST
    return dict(fuel_L=fuel, unmet_pct=100 * Eun / El, unmet_beta_pct=100 * (env["beta"] * res["E_unserved"]).sum() / (env["beta"] * res["E_load"]).sum(),
                dg_hours=res["dg_hours"].sum(), cost_inr=cost, co2_kg=fuel * c.CO2_DIESEL,
                sites_with_unmet_pct=100 * np.mean(res["E_unserved"] > 1e-6))

def run_cycle(env, Tact, Fc, t0, ci, mode, budget_frac=0.5, alpha=0.5, no_beta=False, batt_aware=True,
              batt_physical=True, oracle_budget=None):
    """One 20-h decision cycle. mode in {tafoa, forecast_only, b2, b3, unrestricted}.
    Fc : forecast (M,20) used by the controller (ignored by b2,b3,unrestricted)."""
    h = slice(t0, t0 + c.H)
    e = env
    if not batt_physical:
        e = dict(env); e["Eb"] = np.zeros(c.M); e["Pbat"] = np.zeros(c.M)
    soc0 = e["soc0_frac"][:, ci] * e["Eb"]
    up = e["grid_up"][:, h]
    Pl = c.load_kw(e, Tact[:, h])
    # absolute budget: fraction of the fuel the UNRESTRICTED cascade needs on the REALISED traffic (same for every method)
    ref0 = c.cascade(env, c.load_kw(env, Tact[:, h]), up, env["soc0_frac"][:, ci] * env["Eb"])   # reference always uses the PHYSICAL battery of the base environment
    ref = c.cascade(e, Pl, up, soc0)
    budget = budget_frac * ref0["fuel"].sum() if budget_frac < 5 else 1e12
    if mode == "unrestricted":
        return metrics(e, ref, Pl)
    if mode in ("b2", "b3"):
        order = np.arange(c.M) if mode == "b2" else np.argsort(-e["beta"], kind="stable")
        res = c.cascade(e, Pl, up, soc0, pool=budget, order=order, soc_thr=0.4 if mode == "b2" else None)
        return metrics(e, res, Pl)
    # forecast-driven allocation
    t_ = time.perf_counter()
    Freq, _, _ = c.plan_fuel(e if batt_physical else e, Fc, up, soc0, batt_aware=batt_aware)
    Q, q = c.weighted_score(Fc, alpha)
    beta = np.ones(c.M) if no_beta else e["beta"]
    if mode == "tafoa":
        score = q * beta / (Freq + 1e-3)
    else:                                   # forecast_only (B4): ranks by demand only
        score = q
    quota = c.greedy_select(score, Freq, budget)
    res = c.cascade(e, Pl, up, soc0, quota=quota)
    out = metrics(e, res, Pl); out["dispatch_ms"] = 1000 * (time.perf_counter() - t_)
    return out

def evaluate(configs, F, Tact, grid="moderate", batt_scale=1.0, dg_scale=1.0, load_scale=1.0, budget_frac=0.5, alpha=0.5, repl=REPL, seed0=0):
    rows = []
    for r in range(repl):
        rng = np.random.default_rng(1000 + seed0 + r)
        env = c.make_env(rng, _B, grid=grid, batt_scale=batt_scale, dg_scale=dg_scale)
        env["Tcap"] = env["Tcap"] / load_scale
        for name, cfg in configs.items():
            agg = []
            for ci, t0 in enumerate(c.CYCLE_STARTS):
                Fc = forecast_for(F[cfg.get("fc", "lstm")], t0) if cfg.get("fc") else None
                kw = {k: v for k, v in cfg.items() if k != "fc"}
                kw.setdefault("budget_frac", budget_frac); kw.setdefault("alpha", alpha)
                agg.append(run_cycle(env, Tact, Fc, t0, ci, **kw))
            d = pd.DataFrame(agg)
            row = {"config": name, "rep": r}
            for k in d.columns:
                row[k] = d[k].sum() if k in ("fuel_L", "dg_hours", "cost_inr", "co2_kg", "dispatch_ms") else d[k].mean()
            rows.append(row)
    return pd.DataFrame(rows)

_B = None
def setup(tag="base"):
    global _B
    T, p = c.gen_traffic(); _B = p["B"]
    Ttest, _ = c.gen_traffic(events=(tag == "events"))
    F = {}
    for k in ["lstm","gru","lstm_cnn","gru_cnn","persistence","seasonal_mean7","last_value"]:
        F[k] = np.load(f"{OUT}/pred_{tag}_{k}.npy")
    for k in ["pso_lstm","ga_lstm","abc_lstm","mopso_lstm"]:
        if os.path.exists(f"{OUT}/pred_{tag}_{k}.npy"): F[k] = np.load(f"{OUT}/pred_{tag}_{k}.npy")
    F["oracle"] = np.load(f"{OUT}/Y_{tag}.npy")
    return Ttest, F

def summarize(df, ref=None):
    g = df.groupby("config")
    cols = [c_ for c_ in df.columns if c_ not in ("config", "rep")]
    mean = g[cols].mean(); sd = g[cols].std()
    return mean, sd
