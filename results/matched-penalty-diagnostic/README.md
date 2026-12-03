# Recall loss at two common ridge penalties

The comparison at common penalties was motivated by variation in the term shares at the previously selected penalties.

Every participant and all ten native input maps were scored at relative ridge penalties 1 and 10. This analysis uses the same participants, first-to-repeat direction, inputs, training labels, target-calibration states and held-out signals as the transfer-selected comparison. Within each participant and map, switching penalty changes the frozen readout, while the graph pair, state displacements and unlabeled alignment transforms stay fixed. The effective ridge penalty is relative to the mean variance of the source training states.

| Scan collection and reconstruction | Relative penalty | Unaligned loss (R²) | Source-error share | CORAL minus parcel source-error term (R²) | Parcel minus CORAL repeat recall (R²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| NKI deterministic | 1 | 0.3483 | 19.0% | 0.0090 | −0.0680 |
| NKI deterministic | 10 | 0.1103 | 50.8% | 0.0099 | 0.0155 |
| NKI probabilistic | 1 | 0.2995 | 18.1% | 0.0090 | −0.0318 |
| NKI probabilistic | 10 | 0.0905 | 50.1% | 0.0098 | 0.0181 |
| Beijing | 1 | 0.1902 | 8.1% | 0.0120 | −0.0041 |
| Beijing | 10 | 0.0430 | 30.3% | 0.0074 | 0.0105 |

The source-error term was larger for CORAL than for parcel rescaling in all six conditions. At 1, CORAL gave higher mean repeat recall under both NKI reconstructions. The Beijing recall contrast at 1 had a pointwise paired 95% interval spanning zero. At 10, parcel rescaling gave higher mean recall in all three comparisons. From 1 to 10, the source-error contribution grew as a *fraction* of the unaligned loss while its absolute cohort mean fell in all three settings. The two NKI reconstructions use the same 25 individuals; Beijing contributes 57.

## Files

- `protocol.md` records design choices .
- `participant_map.csv` contains 6,420 scored rows (1,070 participant–map pairs across the three reconstructions/cohort settings, two penalties, three methods). `participant_mean.csv` averages the ten maps within each person, penalty and method.
- `summary.csv` reports absolute scores and signed terms, their loss shares within each method, and paired difference scores for each fixed penalty. `total` is source minus repeat recall; `overall`, `regional`, `joint` and `cross` are its four additive terms. A positive `coral_minus_parcel` value under `total` means that parcel rescaling has higher recall. The sign under `repeat_r2` is opposite. A positive value under `cross` means CORAL incurs more loss from alignment of the prediction change with the source residual. All shares divide the cohort's mean term by its mean total loss within the same method and penalty.
- `penalty_contrasts.csv` reports 10 minus 1 for each result; differences between shares are in percentage points. `pipeline_contrasts.csv` reports probabilistic minus deterministic within the same NKI people. Counts of positive and negative participant values apply to scores and signed terms, and are left blank for ratios of cohort means.
- `map_summary.csv` gives descriptive cohort means within each map. Maps reuse the same participants. `validation.json` records simulations, checksums of the NKI arrays, closure and replay comparisons against the archived selected-penalty results and the separate native unaligned score calculation.

All intervals are pointwise percentile intervals from 10,000 resamples of participants with replacement. The same participant draws are used across methods and penalties and across the two NKI reconstructions. The primary condition means and intervals average maps within each participant first. The 20 probabilistic pairs whose transfer-selected penalty was 100 were additionally replayed at 100 for verification; these extra scores are excluded from all fixed-penalty summaries.

## Reproduction

From the project root, with the pinned analysis environment, prepared study inputs and existing reference results:

```text
python scripts/matched_penalty_diagnostic.py
```

The NKI source archive is hash-checked before loading. The script accepts `--source` and `--reference` to locate the NKI input HDF and prepared reference NPZ, and `--output` for a separate result directory.
