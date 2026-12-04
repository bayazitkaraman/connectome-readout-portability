# Decoding a repeated movie across recorded sessions

The unit of analysis is one mouse with cells tracked across two visits in primary visual cortex. The source readout predicts the mean grayscale value of a movie frame from the dF/F response six frames later. The target is a property of the released movie template. Physical screen luminance was not measured in this analysis. Protocols A and B had different stimulus batteries, so the result describes an across-session change for the shared clip.

The complete design, eligibility criteria, repetition split and statistical comparisons are in `protocol.md`. Repeating the clip across training and testing supports a test of held-out presentations. Assessing generalization to other clips would require a different stimulus split.

## Reproduce

Run the fetcher and then `run_allen.py` using an environment with the baseline study dependencies. The scoring script takes `--project` for the unpacked v0.5.1 study directory, `--pairs` for the directory of twenty extracted NPZ files, and `--output` for the derived results. The defaults locate the original study in this workspace. The model imports the original centered ridge fitter and the covariance and marginal-alignment routines. No connectome or reservoir simulation is needed to score the recordings.

```sh
python run_allen.py --project /path/to/unpacked-study --pairs data-work/pairs --output results
python plot_allen.py --estimates results/estimates.csv --trial-reference results/trial_reference.csv --output .
```

## Results files

Across the 20 mice, the decoder explained more repeat-session variance at the correct frame timing than at any of the 715 displaced movie phases for each method. Mean held-out repeat R² was 0.105 with the original cell signals, 0.067 after per-cell rescaling and 0.072 after CORAL. CORAL exceeded per-cell rescaling by 0.006 R² on average (95% paired mouse bootstrap interval −0.034 to 0.025). Both alignment-versus-unaligned intervals also included zero. Validation selected 30, the largest ridge penalty tested, for CORAL in every mouse, so the comparison is conditional on this grid. At a common ridge penalty of 1, the mean squared prediction change between unaligned sessions was 0.203 in units of target variance. Different presentations within the source session alone gave 0.208, which shows the size of trial-to-trial variation in this recording task.

At a fixed penalty of 1, CORAL reduced repeat R² by 0.243 relative to the unaligned decoder (95% paired interval −0.354 to −0.143). At 30, both CORAL and per-cell rescaling increased repeat R² by about 0.025 relative to unaligned predictions. These comparisons use identical weights at each penalty. For the unaligned decoder at 1, the four signed loss components were 0.118, 0.085, −0.0003 and −0.119 across sessions. The corresponding values were 0.120, 0.088, 0.0004 and −0.193 between independent presentations within the source session. The mean total loss was 0.084 across sessions and 0.015 within the source session (paired difference 0.068, interval 0.007 to 0.126).

- `mouse_fixed.csv` gives held-out source and repeat scores, the four signed loss contributions, three prediction-moment contributions and validation MSE for every mouse, method and ridge setting. Columns beginning `within_source_` give the corresponding quantities for the unaligned source decoder on disjoint held-out presentations, repeated across the three rows that share its weights. The normalized contributions sum to the appropriate difference in R² at the same penalty.
- `mouse_selected.csv` contains the corresponding rows when the other mice’s validation data select the ridge penalty separately for each method. Source scores can consequently differ by method in this table.
- `estimates.csv` reports equal-mouse means, method differences and 95% percentile intervals. Each bootstrap draw repeats selection without the evaluated mouse. Confidence intervals use mice as independent units.
- `fixed_gain_counts.csv` gives the number of mice with higher, lower or equal repeat R² for each fixed method pair and ridge penalty, and the paired mean difference and interval. `selection_counts.csv` gives the number of held-out mice assigned each penalty by method.
- `trial_reference.csv` gives four components, their spatial subtotal and total loss for independent within-source presentations, across unaligned sessions and the paired difference between the two comparisons.
- `phase_reference.csv` and `phase_offsets.csv` compare stimulus-aligned repeat predictions against the same predictions scored at displaced movie phases. The offsets are correlated and are summarized descriptively.
- `verification.json` gives the paired file checksums, common stimulus checksum, mouse coverage and discrepancies for the two exact loss identities within and across sessions.

`plot_allen.py` reads the estimated means and intervals directly from the result tables and writes the PDF and PNG of the figure. The manuscript uses the generated PDF.

The mean squared prediction change is stored in `spatial`; it is the sum of the overall, regional and joint terms. The comparison with `within_source_spatial` distinguishes prediction changes between source presentations from those seen across sessions. The latter can contain trial noise, behavioral changes, inter-session differences and errors in cell registration.
