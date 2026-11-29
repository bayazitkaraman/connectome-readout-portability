# Absolute error in matched-noise recall

`participant_map.csv` gives signed and absolute errors in expected recall for each of the 820 first-to-second-visit comparisons. Each prediction uses the displacement measured on that participant's repeat. Signed error is expected recall minus measured repeat recall, in R² units. Absolute error is the magnitude of that difference for one participant and one map. The reduction is isotropic absolute error minus regional absolute error.

`participants.csv` averages each participant's ten map-specific errors. `summary.csv` gives cohort means for those participant averages and separate estimates for individual maps. Its percentile intervals use 10,000 paired participant resamples (NumPy seed 20261129), conditional on the observed maps, input streams and selected penalties. For the reduction, `n_positive` counts participants with smaller error under regional noise. The original matched-noise signed estimates and their intervals are in `results/regional-noise/summary.csv`.

Run `python scripts/jnm_error_analysis.py` from the study root. The calculation checks the evaluated participants, input maps, selected penalties and reconstructed scores against the native first-to-second-visit results.
