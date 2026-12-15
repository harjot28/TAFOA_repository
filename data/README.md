# Data

| File | Rows | Content |
|---|---|---|
| `traffic_base.csv` | 36,000 | Synthetic traffic, 50 sites x 720 hours, seed 42 (generator in `code/common.py`) |
| `traffic_with_events.csv` | 36,000 | Same series with injected events in the test period (2-4 h spikes, regional doubling at 10 sites for 6 h, outages to 10 percent at 5 sites for 8 h, 20 percent level shift at 10 sites) |
| `legacy_29Aug_00-19h_first_run.csv` | 168 h | Observed and predicted hourly traffic, 23 to 29 August 2024, from the first run (Table 6, Figure 5; illustration only, not scored) |

Columns of the traffic files: `site` (1 to 50), `hour_index` (0 to 719), `day`, `hour_of_day`,
`split` (train 0 to 503, validation 504 to 611, test 612 to 719), `traffic_MB` (MB per hour).

All of these are synthetic. The measured data of Section 8.11 are not copied here: see the main README for the Zenodo DOI and
license (CC BY 4.0, Lehoczky et al.). The 20 hourly site series derived from them are in `results/real_data/real_site_hourly_MB.csv`.
