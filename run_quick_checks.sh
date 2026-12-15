#!/usr/bin/env bash
# Reproduces Table 7, the optimality gap and Figures 6 and 7 from the saved results (about 10 seconds, no training).
set -e
cd "$(dirname "$0")"
python code/forecast_metrics.py
python code/optgap.py
python code/make_figures.py
echo "Quick checks finished."
