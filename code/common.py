"""
Shared definitions for the TAFOA revision experiments.
Everything (traffic generator, power model, dispatch simulator) lives here so that
every table in the manuscript can be regenerated from the scripts in this folder.
"""
import numpy as np

# ---------------------------------------------------------------- constants
SEED = 42
M = 50                    # number of simulated cell sites
DAYS = 30                 # simulated days
N = DAYS * 24             # hourly steps
WIN = 24                  # input window h (hours)
H = 20                    # forecast horizon (hours)
TRAIN_END = 504           # 70 %  of 720 h  -> chronological split
VAL_END = 612             # 85 %  (15 % validation)
# test region = [612, 720) ; decision cycles start every 20 h inside it
CYCLE_STARTS = [VAL_END + H * k for k in range(5)]      # 612, 632, 652, 672, 692
TEST_ORIGINS = list(range(VAL_END, N - H + 1))          # hourly forecast origins 612..700 (89)

# ---------------------------------------------------------------- traffic
def gen_traffic(seed=SEED, events=False):
    """Synthetic hourly traffic, T[m,t] in MB/h.
    T_m(t) = max(0, W_d * delta_{m,d} * (B_m + A_m D_m(t) + V_m(t)) + xi_m(t))
    D_m(t) = sin(2 pi (h - phi_m - 12) / 24)   (evening peak, early-morning trough)
    V_m(t) = +0.15 B_m between 09:00 and 21:00 (daytime offset)
    xi_m(t) ~ N(0, (0.05 B_m)^2) (noise);  W_d=0.85 on weekend days;  delta_{m,d} ~ N(1, 0.06^2)
    events=True injects irregular events in the TEST region only (spikes, a regional event,
    cell outages, level shifts) to test robustness to unexpected traffic.
    """
    rng = np.random.default_rng(seed)
    B = rng.uniform(500, 3000, M)
    A = rng.uniform(0.2, 0.4, M) * B
    phi = rng.uniform(0, 3, M)
    t = np.arange(N)
    h = t % 24
    d = t // 24
    S = np.sin(2 * np.pi * (h[None, :] - phi[:, None] - 12) / 24.0)
    P = np.where((h >= 9) & (h <= 21), 0.15, 0.0)[None, :] * B[:, None]
    W = np.where((d % 7) >= 5, 0.85, 1.0)[None, :]
    delta = rng.normal(1.0, 0.06, (M, DAYS))[:, d]
    eps = rng.normal(0, 0.05, (M, N)) * B[:, None]
    T = np.maximum(0.0, W * delta * (B[:, None] + A[:, None] * S + P) + eps)
    if events:
        er = np.random.default_rng(seed + 777)
        lo = VAL_END
        # (i) random local spikes: ~1 per site per 2 days, 2-4 h, +0.5..1.5 B
        for m in range(M):
            n_ev = er.poisson(1.0 * (N - lo) / 48.0)
            for _ in range(n_ev):
                s0 = er.integers(lo, N - 4)
                dur = er.integers(2, 5)
                T[m, s0:s0 + dur] += er.uniform(0.5, 1.5) * B[m]
        # (ii) one regional event: 10 sites x2.0 for 6 h
        ev_sites = er.choice(M, 10, replace=False)
        s0 = lo + 30
        T[ev_sites, s0:s0 + 6] *= 2.0
        # (iii) cell outages: 5 sites drop to 10 % for 8 h
        out_sites = er.choice(M, 5, replace=False)
        s0 = lo + 55
        T[out_sites, s0:s0 + 8] *= 0.10
        # (iv) level shift: 10 sites +20 % from lo+40 onward
        sh_sites = er.choice(M, 10, replace=False)
        T[sh_sites, lo + 40:] *= 1.20
    return T, dict(B=B, A=A, phi=phi)

# ---------------------------------------------------------------- power model
F0, F1 = 0.08415, 0.246        # diesel fuel curve (L/h per kW rated, L/kWh output)  [HOMER form]
ETA = 0.95                     # battery charge / discharge efficiency
SOC_MIN = 0.20                 # minimum state of charge (fraction of capacity)
PRICE_FUEL = 100.0             # INR / L
PRICE_GRID = 8.0               # INR / kWh
BATT_COST = 6.0                # INR per kWh of battery throughput (degradation cost)
CO2_DIESEL = 2.68              # kg CO2 / L
GAMMA_RESERVE = 0.10           # reserve margin on forecast fuel requirement
SCEN_GRID = {"reliable": (0.95, 0.995), "moderate": (0.50, 0.90), "severe": (0.20, 0.50)}

def make_env(rng, B, grid="moderate", batt_scale=1.0, dg_scale=1.0):
    """Static site attributes + grid availability path for one replicate."""
    pmax = rng.uniform(1.5, 2.5, M)                 # kW at full load (3-sector macro BS incl. overhead)
    env = dict(
        P0=0.58 * pmax, Pdyn=0.42 * pmax,           # EARTH-type split: load independent / dependent
        Tcap=1.7 * B,                               # traffic (MB/h) that saturates the radio load
        Pgrid=rng.uniform(2.5, 4.0, M),             # grid feeder capacity when up (kW)
        Eb=rng.uniform(4.0, 12.0, M) * batt_scale,  # battery capacity kWh
        Pdg=rng.uniform(2.5, 4.5, M) * dg_scale,    # DG rated power kW
        beta=rng.uniform(0.5, 1.0, M),              # site criticality
    )
    env["Pbat"] = env["Eb"] / 2.0                   # C/2 power limit
    lo, hi = SCEN_GRID[grid]
    avail = rng.uniform(lo, hi, M)
    D = 4.0                                         # mean outage length (h)
    U = D * avail / (1 - avail)
    p_ud, p_du = 1.0 / U, 1.0 / D
    up = np.zeros((M, N), bool)
    state = rng.random(M) < avail
    for t in range(N):
        up[:, t] = state
        r = rng.random(M)
        state = np.where(state, r >= p_ud, r < p_du)
    env["grid_up"] = up
    env["soc0_frac"] = rng.uniform(0.5, 1.0, (M, len(CYCLE_STARTS)))   # SOC at start of each cycle
    return env

def load_kw(env, T):
    """Standard base-station model: P = P0 + Pdyn * u,  u = min(1, traffic / capacity)."""
    u = np.minimum(1.0, T / env["Tcap"][:, None] if T.ndim == 2 else T / env["Tcap"])
    return env["P0"][:, None] + env["Pdyn"][:, None] * u if T.ndim == 2 else env["P0"] + env["Pdyn"] * u

# ---------------------------------------------------------------- hourly cascade
def cascade(env, Pl, up, soc0, quota=None, batt_aware=True, soc_thr=None, pool=None, order=None):
    """Hourly grid -> battery -> DG power balance over len(Pl[0]) hours (dt = 1 h).
    Pl   : (M,h) load kW;  up : (M,h) grid availability;  soc0 : (M,) kWh
    quota: (M,) per-site fuel quota in litres (None => DG unrestricted per site)
    pool : float shared fuel pool (reactive baselines) or None
    soc_thr: None or fraction -> static-threshold rule (B2): DG takes over below threshold
    Returns dict with arrays of energy/fuel/cost per site."""
    Mh, h = Pl.shape
    soc = soc0.copy()
    Eb = env["Eb"]
    smin = SOC_MIN * Eb
    res = dict(E_unserved=np.zeros(Mh), E_dg=np.zeros(Mh), fuel=np.zeros(Mh), E_grid=np.zeros(Mh),
               E_bdis=np.zeros(Mh), dg_hours=np.zeros(Mh), E_load=Pl.sum(1))
    rem = None if quota is None else quota.astype(float).copy()
    pool_left = pool
    for k in range(h):
        P = Pl[:, k]
        g = up[:, k]
        grid_use = np.where(g, np.minimum(P, env["Pgrid"]), 0.0)
        need = P - grid_use
        # battery discharge (battery-aware = uses stored energy before DG)
        bmax = np.minimum(env["Pbat"], np.maximum(0.0, (soc - smin) * ETA))
        if soc_thr is not None:     # B2: protect battery above threshold, DG below
            bmax = np.where(soc > soc_thr * Eb, bmax, 0.0)
        bdis = np.where(need > 0, np.minimum(need, bmax), 0.0)
        need2 = need - bdis
        # DG
        pdg_want = np.minimum(need2, env["Pdg"])
        run = pdg_want > 1e-9
        fuel_want = np.where(run, F0 * env["Pdg"] + F1 * pdg_want, 0.0)
        if rem is not None:                              # per-site quota (forecast-based allocation)
            can = rem > F0 * env["Pdg"] + 1e-12
            pdg = np.where(can & run, np.minimum(pdg_want, np.maximum(0.0, (rem - F0 * env["Pdg"]) / F1)), 0.0)
            fuel = np.where(pdg > 1e-9, F0 * env["Pdg"] + F1 * pdg, 0.0)
            rem = rem - fuel
        elif pool_left is not None:                      # shared pool, first-come-first-served
            idx = order if order is not None else np.arange(Mh)
            cs = np.cumsum(fuel_want[idx])
            ok_sorted = cs <= pool_left + 1e-12
            ok = np.zeros(Mh, bool); ok[idx] = ok_sorted
            pdg = np.where(ok, pdg_want, 0.0)
            fuel = np.where(ok & run, fuel_want, 0.0)
            pool_left = pool_left - fuel.sum()
        else:
            pdg, fuel = pdg_want, fuel_want
        unserved = need2 - pdg
        # battery charging from spare grid capacity
        chg_room = np.maximum(0.0, (Eb - soc) / ETA)
        chg = np.where(g, np.minimum(np.minimum(env["Pgrid"] - grid_use, env["Pbat"]), chg_room), 0.0)
        soc = soc - bdis / ETA + chg * ETA
        res["E_unserved"] += unserved
        res["E_dg"] += pdg
        res["fuel"] += fuel
        res["E_grid"] += grid_use + chg
        res["E_bdis"] += bdis
        res["dg_hours"] += (pdg > 1e-9)
    res["soc_end"] = soc
    return res

def plan_fuel(env, Tf, up_sched, soc0, batt_aware=True, quota_reserve=GAMMA_RESERVE):
    """Controller's planning step: simulate the cascade on FORECAST traffic and the known grid schedule
    to obtain the forecast fuel requirement F_req[m] (L) for the horizon."""
    Pl = load_kw(env, Tf)
    e = dict(env)
    if not batt_aware:
        e = dict(env); e["Eb"] = np.zeros(M); e["Pbat"] = np.zeros(M)
        s0 = np.zeros(M)
    else:
        s0 = soc0
    r = cascade(e, Pl, up_sched, s0)
    return r["fuel"], r["E_dg"], Pl

def weighted_score(Tf, alpha):
    """Eq. weighted future demand Q_m = sum_k exp(-alpha (k-1)) T_hat_m(t+k)  and min-max normalisation q_m."""
    w = np.exp(-alpha * np.arange(Tf.shape[1]))
    Q = Tf @ w
    q = (Q - Q.min()) / (Q.max() - Q.min() + 1e-9)
    return Q, q

def greedy_select(score, freq, budget_L, reserve=GAMMA_RESERVE):
    """Algorithm 2: sort by S_m, add sites while cumulative quota fits the fuel budget."""
    quota = np.zeros_like(freq)
    left = budget_L
    for m in np.argsort(-score, kind="stable"):
        if freq[m] <= 0:
            continue
        need = freq[m] * (1 + reserve)
        if need <= left + 1e-12:
            quota[m] = need
            left -= need
    return quota
