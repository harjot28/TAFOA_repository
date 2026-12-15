import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sim, numpy as np, pandas as pd
from scipy import stats
R=os.path.join(ROOT, "results") + "/"
Tt,F=sim.setup('base')
main={"B1 persistence+TAFOA rule":dict(mode="tafoa",fc="persistence"),"B2 static threshold":dict(mode="b2"),"B3 rule-based (criticality)":dict(mode="b3"),
 "B4 forecast-only priority":dict(mode="forecast_only",fc="lstm"),"TAFOA (LSTM)":dict(mode="tafoa",fc="lstm"),"Oracle forecast (reference)":dict(mode="tafoa",fc="oracle"),
 "Unrestricted DG (reference)":dict(mode="unrestricted")}
df=sim.evaluate(main,F,Tt,repl=30); df.to_csv(R+"dispatch_main_raw.csv",index=False)
cols=["fuel_L","unmet_pct","unmet_beta_pct","dg_hours","cost_inr","co2_kg"]
g=df.groupby("config")[cols]; m=g.mean(); sd=g.std(); m.to_csv(R+"dispatch_main_mean.csv"); sd.to_csv(R+"dispatch_main_sd.csv")
print(m.round(2)); 
# paired tests TAFOA vs others (30 paired replicates)
rows=[]
base=df[df.config=="TAFOA (LSTM)"].set_index("rep")
for c_ in df.config.unique():
    if c_=="TAFOA (LSTM)": continue
    o=df[df.config==c_].set_index("rep")
    for k in ["fuel_L","unmet_pct","cost_inr"]:
        dif=base[k]-o[k]; t,p=stats.ttest_rel(base[k],o[k]); w=stats.wilcoxon(dif).pvalue if (dif!=0).any() else 1
        bs=np.random.default_rng(0).choice(dif.values,(5000,len(dif))).mean(1)
        rows.append(dict(vs=c_,metric=k,mean_diff=dif.mean(),ci_lo=np.percentile(bs,2.5),ci_hi=np.percentile(bs,97.5),p_t=p,p_wilcoxon=w))
pd.DataFrame(rows).to_csv(R+"dispatch_paired_tests.csv",index=False); print(pd.DataFrame(rows).round(4).to_string())
abl={"Full TAFOA":dict(mode="tafoa",fc="lstm"),"Without LSTM (persistence forecast)":dict(mode="tafoa",fc="persistence"),"Without LSTM (7-day mean forecast)":dict(mode="tafoa",fc="seasonal_mean7"),
 "Without criticality beta":dict(mode="tafoa",fc="lstm",no_beta=True),"Battery-unaware controller (battery physically present)":dict(mode="tafoa",fc="lstm",batt_aware=False),
 "Battery physically unavailable":dict(mode="tafoa",fc="lstm",batt_physical=False,batt_aware=False),"Without fuel constraint":dict(mode="tafoa",fc="lstm",budget_frac=10)}
da=sim.evaluate(abl,F,Tt,repl=30); da.to_csv(R+"ablation_raw.csv",index=False); ma=da.groupby("config")[cols].mean(); ma.to_csv(R+"ablation_mean.csv"); print(ma.round(2))
fcs={k:dict(mode="tafoa",fc=k) for k in ["lstm","gru","lstm_cnn","gru_cnn","persistence","seasonal_mean7","oracle"]}
df2=sim.evaluate(fcs,F,Tt,repl=30); df2.to_csv(R+"forecast_in_framework_raw.csv",index=False); print(df2.groupby("config")[cols].mean().round(2))
al=[]
for a in [0.1,0.25,0.5,1.0,1.5,2.0]:
    x=sim.evaluate({"TAFOA":dict(mode="tafoa",fc="lstm")},F,Tt,repl=30,alpha=a); x["alpha"]=a; al.append(x)
al=pd.concat(al); al.to_csv(R+"alpha_raw.csv",index=False); print(al.groupby("alpha")[cols].mean().round(2))
sc=[]
for name,kw in [("grid reliable",dict(grid="reliable")),("grid moderate",dict()),("grid severe",dict(grid="severe")),("battery x0.5",dict(batt_scale=0.5)),("battery x2",dict(batt_scale=2.0)),
  ("DG x0.75",dict(dg_scale=0.75)),("DG x1.5",dict(dg_scale=1.5)),("low traffic (load x0.7)",dict(load_scale=0.7)),("high traffic (load x1.3)",dict(load_scale=1.3)),
  ("fuel budget 30%",dict(budget_frac=0.3)),("fuel budget 70%",dict(budget_frac=0.7))]:
    x=sim.evaluate({k:main[k] for k in ["B2 static threshold","B3 rule-based (criticality)","TAFOA (LSTM)","B1 persistence+TAFOA rule"]},F,Tt,repl=20,**kw); x["scenario"]=name; sc.append(x)
sc=pd.concat(sc); sc.to_csv(R+"scenarios_raw.csv",index=False)
print(sc.groupby(["scenario","config"])[["fuel_L","unmet_pct","cost_inr"]].mean().round(2).to_string())
