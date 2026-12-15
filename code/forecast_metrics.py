"""Table 7: forecast accuracy of all models on the test set (4,450 sequences x 20 h = 89,000 forecasts).
Reads results/Y_base.npy and results/pred_base_<model>.npy, writes results/forecast_accuracy_table7.csv."""
import os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
Y = np.load(os.path.join(R, "Y_base.npy"))
names = {"lstm": "Stacked LSTM (proposed)", "gru": "GRU", "gru_cnn": "GRU-CNN", "lstm_cnn": "LSTM-CNN",
         "persistence": "Previous-day persistence", "seasonal_mean7": "7-day seasonal mean", "last_value": "Last value"}
rows = []
for k, lab in names.items():
    P = np.load(os.path.join(R, f"pred_base_{k}.npy")); e = P - Y
    rows.append(dict(model=lab, MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
                     WAPE_pct=100 * np.abs(e).sum() / np.abs(Y).sum(),
                     sMAPE_pct=100 * np.mean(2 * np.abs(e) / (np.abs(Y) + np.abs(P) + 1e-9)),
                     R2=1 - (e ** 2).sum() / ((Y - Y.mean()) ** 2).sum()))
# Seasonal ARIMA was run only at the five decision-cycle origins (250 sequences)
import sys; sys.path.insert(0, os.path.join(ROOT, "code")); import common as c
m = np.isin(np.load(os.path.join(R, "origins_base.npy"))[:, 1], c.CYCLE_STARTS)
A = np.load(os.path.join(R, "pred_base_arima.npy"))[m]; L = np.load(os.path.join(R, "pred_base_lstm.npy"))[m]; Ym = Y[m]
for lab, P in (("Seasonal ARIMA (250 sequences)", A), ("Stacked LSTM on the same 250 sequences", L)):
    e = P - Ym
    rows.append(dict(model=lab, MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
                     WAPE_pct=100 * np.abs(e).sum() / np.abs(Ym).sum(),
                     sMAPE_pct=100 * np.mean(2 * np.abs(e) / (np.abs(Ym) + np.abs(P) + 1e-9)),
                     R2=1 - (e ** 2).sum() / ((Ym - Ym.mean()) ** 2).sum()))
d = pd.DataFrame(rows); d.to_csv(os.path.join(R, "forecast_accuracy_table7.csv"), index=False)
print(d.round(3).to_string(index=False))
