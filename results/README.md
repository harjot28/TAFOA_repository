# Results

Every file here is produced by a script in `code/` (see the table-to-file map in the main README).
`pred_*.npy` are the saved forecasts (shape: sequences x 20 hours) so that all dispatch results can be regenerated without retraining.
`origins_*.npy` / `Y_*.npy` hold the forecast origins and the true values of the test sequences.
`info_*.json` hold training time, epochs and parameter counts of each model; `*.log` are the console logs of the runs.
`real_data/` holds the outputs of `code/real_data_validation_slovak.py` (Table 23).
