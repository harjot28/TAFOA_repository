import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
"""Optimality gap of the greedy ratio heuristic (Algorithm 2) against the exact 0/1 knapsack optimum of Eqs (24)-(25), same instances as the main experiment."""
import sim, numpy as np, pandas as pd, common as c
from scipy.optimize import milp, LinearConstraint, Bounds
Tt, F = sim.setup('base')
rows = []
for r in range(30):
    rng = np.random.default_rng(1000 + r)
    env = c.make_env(rng, sim._B, grid="moderate")
    for ci, t0 in enumerate(c.CYCLE_STARTS):
        h = slice(t0, t0 + c.H); soc0 = env["soc0_frac"][:, ci] * env["Eb"]; up = env["grid_up"][:, h]
        Pl = c.load_kw(env, Tt[:, h]); ref0 = c.cascade(env, Pl, up, soc0); budget = 0.5 * ref0["fuel"].sum()
        Fc = sim.forecast_for(F["lstm"], t0)
        Freq, _, _ = c.plan_fuel(env, Fc, up, soc0); Q, q = c.weighted_score(Fc, 0.5)
        val = q * env["beta"]; w = Freq * (1 + c.GAMMA_RESERVE); ok = Freq > 0
        quota = c.greedy_select(val / (Freq + 1e-3), Freq, budget); vg = (val * (quota > 0)).sum()
        idx = np.where(ok)[0]
        res = milp(-val[idx], constraints=LinearConstraint(w[idx][None, :], -np.inf, budget), integrality=np.ones(len(idx)), bounds=Bounds(0, 1))
        vo = -res.fun
        rows.append(dict(rep=r, cycle=ci, eligible=len(idx), funded_greedy=int((quota > 0).sum()), funded_opt=int(round(res.x.sum())), value_greedy=vg, value_opt=vo, gap_pct=100 * (vo - vg) / vo if vo > 0 else 0.0))
d = pd.DataFrame(rows); d.to_csv(os.path.join(ROOT, "results", "optimality_gap.csv"), index=False)
print(len(d), "instances; mean gap %.2f%%, median %.2f%%, max %.2f%%, optimal in %d (%.0f%%)" % (d.gap_pct.mean(), d.gap_pct.median(), d.gap_pct.max(), (d.gap_pct < 1e-6).sum(), 100 * (d.gap_pct < 1e-6).mean()))
print(d[["eligible", "funded_greedy", "funded_opt"]].mean().round(1).to_dict())
# dispatch effect of exact selection
fg=[];fo=[];ug=[];uo=[]
for r in range(30):
    rng = np.random.default_rng(1000 + r); env = c.make_env(rng, sim._B, grid="moderate")
    a=[0,0,0,0,0,0]
    for ci, t0 in enumerate(c.CYCLE_STARTS):
        h = slice(t0, t0 + c.H); soc0 = env["soc0_frac"][:, ci] * env["Eb"]; up = env["grid_up"][:, h]
        Pl = c.load_kw(env, Tt[:, h]); budget = 0.5 * c.cascade(env, Pl, up, soc0)["fuel"].sum()
        Fc = sim.forecast_for(F["lstm"], t0); Freq, _, _ = c.plan_fuel(env, Fc, up, soc0); Q, q = c.weighted_score(Fc, 0.5)
        val = q * env["beta"]; w = Freq * 1.1; idx = np.where(Freq > 0)[0]
        qg = c.greedy_select(val / (Freq + 1e-3), Freq, budget)
        res = milp(-val[idx], constraints=LinearConstraint(w[idx][None, :], -np.inf, budget), integrality=np.ones(len(idx)), bounds=Bounds(0, 1))
        qo = np.zeros(c.M); qo[idx] = np.round(res.x) * w[idx]
        for k,(qq) in enumerate((qg,qo)):
            x = c.cascade(env, Pl, up, soc0, quota=qq); a[k*3]+=x["fuel"].sum(); a[k*3+1]+=x["E_unserved"].sum(); a[k*3+2]+=x["E_load"].sum()
    fg.append(a[0]); ug.append(100*a[1]/a[2]); fo.append(a[3]); uo.append(100*a[4]/a[5])
print("greedy fuel %.2f unmet %.3f | exact fuel %.2f unmet %.3f" % (np.mean(fg), np.mean(ug), np.mean(fo), np.mean(uo)))
