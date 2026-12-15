import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sim, numpy as np, pandas as pd, json
R=os.path.join(ROOT, "results") + "/"
Tt,F=sim.setup('base')
Y=F["oracle"]
rows=[]
for k in ["lstm","pso_lstm","ga_lstm","abc_lstm","mopso_lstm","persistence"]:
    e=F[k]-Y; rows.append(dict(model=k,MAE=np.abs(e).mean(),RMSE=np.sqrt((e**2).mean()),WAPE=100*np.abs(e).sum()/Y.sum()))
fm=pd.DataFrame(rows); fm.to_csv(R+"tuned_forecast_metrics.csv",index=False); print(fm.round(2))
# bootstrap difference in MAE vs the default LSTM over forecast origins
rng=np.random.default_rng(0); o=np.load(R+"origins_base.npy"); t=o[:,1]; ut=np.unique(t)
out=[]
for k in ["pso_lstm","ga_lstm","abc_lstm","mopso_lstm"]:
    d=np.abs(F[k]-Y).mean(1)-np.abs(F["lstm"]-Y).mean(1)
    per=np.array([d[t==u].mean() for u in ut]); bs=[per[rng.integers(0,len(ut),len(ut))].mean() for _ in range(1000)]
    out.append(dict(model=k,diff=per.mean(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5)))
pd.DataFrame(out).to_csv(R+"tuned_forecast_bootstrap.csv",index=False); print(pd.DataFrame(out).round(2))
cfg={k:dict(mode="tafoa",fc=k) for k in ["lstm","pso_lstm","ga_lstm","abc_lstm","mopso_lstm"]}
df=sim.evaluate(cfg,F,Tt,repl=30); df.to_csv(R+"tuned_in_framework_raw.csv",index=False)
cols=["fuel_L","unmet_pct","unmet_beta_pct","dg_hours","cost_inr","co2_kg"]
m=df.groupby("config")[cols].mean(); m.to_csv(R+"tuned_in_framework_mean.csv"); print(m.round(2))
