#!/usr/bin/env bash
# Full reproduction of the synthetic-data experiments (TensorFlow, CPU; several hours in total).
set -e
cd "$(dirname "$0")"
for m in lstm gru lstm_cnn gru_cnn; do python code/forecast.py base $m; done
python code/forecast.py base stat
python code/arima_stage.py base
python code/forecast.py events lstm
python code/tune.py
python code/analysis2.py
python code/run_dispatch.py
python code/run_tuned.py
python code/optgap.py
python code/memprof.py
python code/make_figures.py
python code/make_figure4.py
echo "Done. Real-data validation (Table 23) is separate: see README."
