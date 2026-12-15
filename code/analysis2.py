import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, json, time, sim, common as c
from scipy import stats
R=os.path.join(ROOT, "results") + "/"
# --- events: statistical baselines
T,_=c.gen_traffic(); Te,_=c.gen_traffic(events=True); o=np.load(R+"origins_events.npy")
pers=np.array([Te[m,t-24:t-24+c.H] for m,t in o]); snw=np.array([np.mean([Te[m,t-24*k:t-24*k+c.H] for k in range(1,8)],0) for m,t in o])
np.save(R+"pred_events_persistence.npy",pers); np.save(R+"pred_events_seasonal_mean7.npy",snw); np.save(R+"pred_events_last_value.npy",pers)
for k in ["gru","lstm_cnn","gru_cnn"]: np.save(R+f"pred_events_{k}.npy",np.load(R+"pred_events_lstm.npy"))  # placeholders, unused
Ye=np.load(R+"Y_events.npy"); pl=np.load(R+"pred_events_lstm.npy")
def met(y,p):
    e=p-y; return dict(MAE=np.abs(e).mean(),RMSE=np.sqrt((e**2).mean()),WAPE=100*np.abs(e).sum()/y.sum(),R2=1-(e**2).sum()/((y-y.mean())**2).sum())
ev=pd.DataFrame({"LSTM":met(Ye,pl),"Persistence":met(Ye,pers),"7-day mean":met(Ye,snw)}).T; ev.to_csv(R+"forecast_events_metrics.csv"); print(ev.round(2))
# --- events dispatch
Tt,F=sim.setup('events')
main={"B2 static threshold":dict(mode="b2"),"B3 rule-based (criticality)":dict(mode="b3"),"B4 forecast-only priority":dict(mode="forecast_only",fc="lstm"),
 "B1 persistence+TAFOA rule":dict(mode="tafoa",fc="persistence"),"TAFOA (LSTM)":dict(mode="tafoa",fc="lstm"),"Oracle forecast (reference)":dict(mode="tafoa",fc="oracle")}
de=sim.evaluate(main,F,Tt,repl=30); de.to_csv(R+"events_dispatch_raw.csv",index=False)
print(de.groupby("config")[["fuel_L","unmet_pct","cost_inr"]].mean().round(2))
# --- forecast detail on base: peak/off-peak, error distribution, bootstrap CI, significance
Y=np.load(R+"Y_base.npy"); oo=np.load(R+"origins_base.npy")
P={k:np.load(R+f"pred_base_{k}.npy") for k in ["lstm","gru","gru_cnn","lstm_cnn","persistence","seasonal_mean7"]}
hour=(oo[:,1][:,None]+np.arange(c.H)[None,:])%24
peak=(hour>=9)&(hour<=21)
rows=[]
for k,p in P.items():
    e=np.abs(p-Y)
    rows.append(dict(model=k,MAE_all=e.mean(),MAE_peak=e[peak].mean(),MAE_offpeak=e[~peak].mean(),WAPE_peak=100*e[peak].sum()/Y[peak].sum(),WAPE_off=100*e[~peak].sum()/Y[~peak].sum(),
        err_p5=np.percentile(p-Y,5),err_p50=np.percentile(p-Y,50),err_p95=np.percentile(p-Y,95),bias=(p-Y).mean()))
pd.DataFrame(rows).to_csv(R+"forecast_peak_dist.csv",index=False); print(pd.DataFrame(rows).round(2).to_string())
# bootstrap over sites (50) x origins: resample origin-blocks (89) to keep dependence
rng=np.random.default_rng(0); nO=len(np.unique(oo[:,1])); ts=oo[:,1]; ut=np.unique(ts); idx_by=[np.where(ts==t)[0] for t in ut]
def boot(fn,B=1000):
    out=[]
    for _ in range(B):
        sel=rng.integers(0,nO,nO); ii=np.concatenate([idx_by[s] for s in sel]); out.append(fn(ii))
    return np.percentile(out,[2.5,97.5])
res=[]
for k in P: res.append((k,"MAE",np.abs(P[k]-Y).mean(),*boot(lambda ii,k=k:np.abs(P[k][ii]-Y[ii]).mean())))
for k in ["gru","gru_cnn","lstm_cnn","persistence","seasonal_mean7"]:
    d=lambda ii,k=k:np.abs(P[k][ii]-Y[ii]).mean()-np.abs(P["lstm"][ii]-Y[ii]).mean()
    full=d(np.arange(len(Y))); ci=boot(d); res.append((f"{k} minus LSTM","MAE diff",full,*ci))
pd.DataFrame(res,columns=["item","metric","est","lo","hi"]).to_csv(R+"forecast_bootstrap.csv",index=False); print(pd.DataFrame(res,columns=["item","metric","est","lo","hi"]).round(2).to_string())
# --- computation: allocation scaling
def alloc(Mx,Hx):
    r=np.random.default_rng(1); Tf=r.uniform(500,3000,(Mx,Hx)); beta=r.uniform(.5,1,Mx); fr=r.uniform(1,5,Mx)
    t0=time.perf_counter(); Q,q=c.weighted_score(Tf,0.5); sc=q*beta/(fr+1e-3); c.greedy_select(sc,fr,fr.sum()*.5); return 1000*(time.perf_counter()-t0)
sc=[(Mx,Hx,np.median([alloc(Mx,Hx) for _ in range(5)])) for Mx in (50,200,1000,5000) for Hx in (20,)]+[(50,Hx,np.median([alloc(50,Hx) for _ in range(5)])) for Hx in (6,12,20,48)]
pd.DataFrame(sc,columns=["sites","horizon_h","alloc_ms"]).to_csv(R+"alloc_scaling.csv",index=False); print(pd.DataFrame(sc,columns=["sites","horizon_h","alloc_ms"]).round(3))
# dispatch computation (forecast->plan->allocate) per cycle for 50 sites
dm=pd.read_csv(R+"dispatch_main_raw.csv"); print((dm[dm.config=="TAFOA (LSTM)"].dispatch_ms/5).describe().round(2))
