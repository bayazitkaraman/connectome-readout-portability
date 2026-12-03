# Prediction moments and frozen recall loss

The prediction-moment analysis followed examination of the common-penalty results. It describes how the observed differences in repeat recall split into covariance, variance and mean-error contributions.

This analysis replays the ten native input maps at relative ridge penalties 1 and 10. The same 25 NKI participants contribute deterministic and probabilistic reconstructions. The Beijing cohort contributes 57 participants. The unaligned repeat, parcel rescaling, and target-to-source CORAL at 1% covariance shrinkage share one source readout, one label stream and one source prediction within each participant, map and penalty.

## Definitions

For one recall delay, let `y` be the delayed simulated input, `s` its frozen source prediction, `t` its frozen prediction on the unaligned or transformed repeat, and `V = Var(y)`. Means, population variances and covariances use all 2,048 held-out observations from the same four test streams. Define the source and target biases by `b_s = mean(s) − mean(y)` and `b_t = mean(t) − mean(y)`.

| Signed contribution, in R² units | Column | Expression |
| --- | --- | --- |
| Loss of prediction covariance with the input | `lost_input_covariance` | `2 [Cov(y,s) − Cov(y,t)] / V` |
| Change in prediction variance | `prediction_variance_change` | `[Var(t) − Var(s)] / V` |
| Change in squared prediction bias | `squared_bias_change` | `(b_t² − b_s²) / V` |
| Coupling with the source prediction | `source_prediction_coupling` | `2 [Cov(s,t) − Var(s)] / V` |
| Contribution from the mean source error | `mean_error_coupling` | `2 b_s (b_t − b_s) / V` |

The first three rows sum to the measured loss, `source_r2 − repeat_r2`. The first, fourth and fifth rows sum to the source-error term, `2 mean[(s−y)(t−s)] / V`. In the four-part diagnostic that term is added to `spatial_term = mean[(t−s)²] / V`. The source–repeat covariance enters these two terms with opposite signs and cancels from total loss. The bias corrections allow nonzero mean prediction error on held-out observations with an intercept fitted on a separate stream.

## What differed between CORAL and parcel rescaling

The table gives the signed contributions to CORAL minus parcel loss (a negative total favors CORAL). Recall and the loss terms are in R² units. Values are rounded after averaging over delays, maps and participants.

| Data series | Relative ridge | Twice the loss of input covariance | Prediction variance change | Squared bias change | Total difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| NKI deterministic | 1 | 0.06087 | −0.12845 | −0.00044 | −0.06802 |
| NKI deterministic | 10 | 0.04007 | −0.02452 | −0.00005 | 0.01550 |
| NKI probabilistic | 1 | 0.05992 | −0.09138 | −0.00031 | −0.03177 |
| NKI probabilistic | 10 | 0.03766 | −0.01952 | −0.00002 | 0.01812 |
| Beijing | 1 | 0.04314 | −0.04709 | −0.00019 | −0.00414 |
| Beijing | 10 | 0.01987 | −0.00938 | <0.00001 in magnitude | 0.01049 |

The CORAL prediction had lower covariance with the input and lower variance than the parcel-rescaled prediction in all six mean comparisons. At ridge 1, the variance difference outweighed the covariance cost in each point estimate, with the Beijing interval for total loss including zero. At ridge 10 the covariance cost was larger in all three series. In the source-error term, the signed source-prediction coupling partially offset the loss of input covariance in every comparison. For example, the absolute deterministic NKI CORAL source-error term at ridge 10 was 0.06361, comprising 0.16571 from lost input covariance, −0.10220 from source coupling and 0.00010 from the mean interaction.

## Files and averaging

- `participant_map_delay.csv.gz` contains the measured means, variances, all three covariances and normalized signed contributions for each of the 64,200 participant–map–penalty–method–delay records. Raw moment columns retain the original signal units.
- `participant_map.csv.gz` gives equal-weight averages across the ten delays for each of 6,420 cases. Each signed contribution is first normalized by its own delay's input variance. Ratios constructed after averaging raw moments can differ from these reported contributions.
- `participant_mean.csv` contains each participant's ten-map mean normalized contributions, scores and loss by method and penalty.
- `summary.csv` averages participants equally. The condition `coral_minus_parcel` subtracts each participant's parcel result from their CORAL result. For terms expressed as losses, a positive difference is a larger loss contribution under CORAL. Pointwise intervals use 10,000 percentile bootstrap draws over participants with maps, penalties and methods kept together. The two NKI reconstructions use the same participants.
- `validation.json` records per-delay numerical closure, hashes of the paired NKI graphs and agreement with the archived frozen diagnostic.

From the study root, with the documented provider inputs and matched-penalty results in place, run `python scripts/prediction_moments.py`. The analysis uses the archived fitting, calibration and test assignments. No target test labels enter training or alignment.

## Separately selected readouts

After generating the per-delay moments and the `validation_mapwise` choices in `results/alignment-penalty-selection/choices.csv`, run `python scripts/selected_prediction_contrast.py`. It compares the two held-out repeat predictions directly. Write `p` and `c` for the selected parcel and CORAL predictions with respective biases `b_p` and `b_c`. Their three loss contributions are `2[Cov(y,p)−Cov(y,c)]/V`, `[Var(c)−Var(p)]/V` and `(b_c²−b_p²)/V`. They sum to parcel recall minus CORAL recall even when the source fits and penalties differ. The output files `selected_contrast_participant_map.csv`, `selected_contrast_participant.csv` and `selected_contrast_summary.csv` report observed means for this selection procedure. `selected_contrast_validation.json` checks the directly measured recall contrast at each delay.

In deterministic NKI the mapwise-selected CORAL readout had greater covariance with the input than the parcel readout (covariance contribution −0.0280 R²), alongside greater prediction variance (+0.0172). In probabilistic NKI and Beijing, CORAL's variance reductions (−0.0158 and −0.0471) outweighed its covariance costs (+0.0021 and +0.0431). Across all three series the absolute mean bias contribution was below 0.0002 R². The files with fixed relative penalties and those with separately selected relative penalties describe different readouts.

The map-specific covariance contrast for probabilistic NKI was 0.0021 R² (95% interval −0.0163 to 0.0290 with reselection, or −0.0215 to 0.0249 conditional on the observed choices). Supplementary Table S18 gives the two-candidate contrasts and [Table S19](../jnm-diagnostic-tables/S19.csv) gives the six-candidate estimates. [Two-candidate component intervals](selected_contrast_intervals.csv)
