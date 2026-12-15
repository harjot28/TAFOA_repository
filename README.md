# TAFOA: Traffic-Aware Fuel Optimization Algorithm for Diesel-Backed Telecom Sites Using LSTM Demand Forecasting

Code, synthetic data, saved results and figures that regenerate every table and figure of the manuscript.
Authors: Harjot Singh (corresponding author), Nirmal Punetha, Pertik Garg.

The dispatch experiments use **synthetic** traffic (generator in `code/common.py`); the forecaster is additionally tested on **measured** base-station traffic (Section 8.11, below). The power, battery, price and fuel-curve values are
**assumptions** (see Table 3 of the paper); fuel, cost and emission figures are simulation results, not field measurements.

## Folder structure
```
code/       Python scripts (traffic generator, forecasters, dispatch simulator, analyses, figures)
config.json Split boundaries, LSTM settings, power-system constants, seeds
data/       traffic_base.csv, traffic_with_events.csv (generated, 50 sites x 720 h), legacy_29Aug_00-19h_first_run.csv (Table 6)
results/    All result files (CSV, JSON, logs) and saved forecasts (.npy) used in the paper
figures/    Figures 1 to 7 (PNG; Figure 3 also EMF/PDF, Figure 4 also PDF/SVG)
```

## Requirements
Python 3.10 or later; `pip install -r requirements.txt`. Tested with numpy 2.5, pandas 3.0, scipy 1.18, statsmodels 0.15,
matplotlib 3.11, Keras 3.15 with TensorFlow 2.21 (CPU). Everything ran on one CPU with 8 GB memory.

## Quick check (about 10 seconds, no training)
```
python code/forecast_metrics.py     # Table 7 from the saved forecasts
python code/optgap.py               # optimality gap of the greedy allocation (Section 8.9)
python code/make_figures.py         # Figures 6 and 7
```

## Full reproduction (in this order, from the repository folder)
```
python code/forecast.py base lstm      # run once for each model: lstm, gru, lstm_cnn, gru_cnn, stat
                                       # ('stat' also writes the persistence and 7-day mean forecasts)
python code/arima_stage.py base                                       # seasonal ARIMA (250 sequences)
python code/forecast.py events lstm                                   # model applied to the data with injected events
python code/tune.py                                                   # PSO, GA, ABC, MOPSO tuning (Section 8.9)
python code/analysis2.py                                              # peak/off-peak, bootstrap, events, timing, scaling
python code/run_dispatch.py                                           # main comparison, ablations, alpha, scenarios
python code/run_tuned.py                                              # tuned LSTM models in the dispatch simulation
python code/optgap.py ; python code/memprof.py                        # optimality gap, peak memory
python code/make_figures.py ; python code/make_figure4.py             # figures
```
Seeds: 42 for the data and the training; replicate r of the simulation uses seed 1000 + r for site attributes and
grid outage paths. Training with TensorFlow can give slightly different weights on other hardware, so the saved
forecasts (`results/pred_*.npy`) are included; all dispatch results can be regenerated from them without retraining.
Note: the `stat` stage of `forecast.py` can run out of memory on 8 GB; use `arima_stage.py` for ARIMA.

## Which file gives which table or figure
| Manuscript item | Source |
|---|---|
| Tables 2 and 3 (generator, simulation parameters) | `code/common.py`, `config.json` |
| Table 4 (model configuration) | `config.json`, `results/info_base_lstm.json` |
| Table 6 and Figure 5 (first-run 29 Aug illustration) | `data/legacy_29Aug_00-19h_first_run.csv` |
| Table 7 (forecast accuracy) | `results/forecast_accuracy_table7.csv` (`code/forecast_metrics.py`) |
| Table 8 (peak and off-peak, error quantiles) | `results/forecast_peak_dist.csv` |
| Table 9 (bootstrap intervals) | `results/forecast_bootstrap.csv` |
| Tables 10 to 12 (baselines, main comparison, paired tests) | `results/dispatch_main_mean.csv`, `dispatch_main_sd.csv`, `dispatch_main_raw.csv`, `dispatch_paired_tests.csv` |
| Table 13 (effect of the forecaster) | `results/forecast_in_framework_raw.csv` |
| Table 14 (ablation) | `results/ablation_mean.csv`, `ablation_raw.csv` |
| Table 15 (scenarios) | `results/scenarios_raw.csv` |
| Tables 16 and 17 (threshold, decay factor) | `results/theta.json`, `results/alpha_raw.csv` |
| Tables 18 and 19 (injected events) | `results/forecast_events_metrics.csv`, `results/events_dispatch_raw.csv` |
| Table 20 (training and inference cost) | `results/info_base_*.json`, `results/peak_memory.json` |
| Table 21 (scaling of the allocation) | `results/alloc_scaling.csv` |
| Optimality gap text (Section 8.9) | `results/optimality_gap.csv` |
| Table 22 (tuned LSTM models) | `results/tuning_results.json`, `tuned_forecast_metrics.csv`, `tuned_forecast_bootstrap.csv`, `tuned_in_framework_mean.csv` |
| Figure 1 (power flow, illustration) | `figures/Figure1_Power_flow_telecom_tower.png` |
| Figure 2 (experimental setup) | `figures/Figure2_Experimental_Setup.png` |
| Figure 3 (TAFOA framework flowchart) | `figures/Figure3_TAFOA_framework.png/.pdf/.emf` |
| Figure 4 (stacked LSTM architecture) | `figures/Figure4_stacked_LSTM.png/.pdf/.svg`, `code/make_figure4.py` |
| Figure 5 (observed vs predicted, 23 to 29 Aug) | `figures/Figure5_Observed_vs_predicted_23-29Aug.png`, `data/legacy_29Aug_00-19h_first_run.csv` |
| Table 23 (real-data validation) | `results/real_data/real_data_results.csv`, `real_data_info.json`, `code/real_data_validation_slovak.py` |
| Figures 6 and 7 | `figures/*.png`, `code/make_figures.py` |

## Data files
`data/traffic_base.csv` and `data/traffic_with_events.csv` (36,000 rows each): `site` (1 to 50), `hour_index` (0 to 719),
`day`, `hour_of_day`, `split` (train: hours 0 to 503, validation: 504 to 611, test: 612 to 719), `traffic_MB` (MB per hour).
The second file contains the injected events (spikes, a regional event, cell outages, a level shift) in the test period only.

## License and citation
Code and data are released under the MIT License (see `LICENSE`; change it if the journal or the authors prefer another license).
Please cite the paper when using the code or data.

## Real-data validation of the forecaster (Section 8.11, Table 23)

Data are **not redistributed** here (270 MB+). They are openly available under CC BY 4.0:
P. Lehoczky, M. Turcsany, L. Krajcovicova, F. Zatroch, M. Kajan and M. Galinski, *Performance Management Counters from
Live 5G, 4G and 2G Radio Access Network*, Zenodo, https://doi.org/10.5281/zenodo.17815388 (Data Descriptor: Sci. Data 13, 1480, 2026,
https://doi.org/10.1038/s41597-026-07723-0).

1. Download `Dataset_02.zip` from the Zenodo record and unzip it into a folder, for example `real_raw/`, so that the files are in
   `real_raw/Dataset_02/Baseband_02/Dataset_02_LTE_1800.csv` and `Dataset_02_NR_2100.csv`.
2. Run (about 5 to 10 minutes on a CPU, TensorFlow needed):
   `python code/real_data_validation_slovak.py real_raw results/real_data`
3. Outputs: `real_data_results.csv` (Table 23), `real_data_info.json` (sites, interpolated share, sequence counts, training times,
   bootstrap interval), `real_site_hourly_MB.csv` (the 20 hourly site series, MB).

Processing: site traffic = sum of 4G and 5G downlink + uplink data volume of all sectors, aggregated from 15-minute records to
hours; an hour is valid only if all sectors have all four records for both technologies; gaps of at most 2 h are interpolated
(0.24 percent of site-hours); 20 sites with 720 consecutive hours; same split (504/108/108 h), window (24 h), horizon (20 h)
and stacked LSTM as the main experiment; LSTM and GRU averaged over seeds 42, 43, 44. This validates the **forecaster only**:
the data contain no diesel, battery or site-power measurements, so all fuel and cost results remain simulations.

## Repository checklist before publishing
- Replace the placeholders in `CITATION.cff` and `.zenodo.json` (ORCID, e-mail, repository URL, DOI after release).
- Create a GitHub release (for example v1.0.0) and archive it with Zenodo to get a DOI; put that DOI in the paper's Data Availability Statement.
- `sha256sum -c CHECKSUMS.sha256` verifies that all files are unchanged.

## Disclaimer
Fuel, cost and emission numbers come from a simulation with assumed power, battery and price parameters (Table 3 of the paper) and
are not field-measured savings.
