# Penalty selection for each alignment method

The fixed-penalty repeat scores at 1 and 10 had already been examined when method-specific validation was applied to these two candidates.

This analysis compares relative ridge penalties 1 and 10 in two cohorts. The deterministic and probabilistic NKI reconstructions use the same 25 participants. Beijing contributes 57 participants. All ten native input maps were scored in each dataset without alignment, after parcel rescaling and after CORAL at 1% covariance shrinkage.

| Repeat recall on held-out participants, mean R² | Unaligned | Parcel | CORAL | CORAL minus parcel [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| NKI deterministic | 0.0821 | 0.0968 | 0.1076 | 0.0108 [−0.0033, 0.0361] |
| NKI probabilistic | 0.0961 | 0.1194 | 0.1331 | 0.0137 [0.0009, 0.0316] |
| Beijing | 0.1266 | 0.1913 | 0.1954 | 0.0041 [−0.00003, 0.0109] |

The table uses **map-specific, participant-excluded validation**. For each participant, alignment method and map, the other participants' mean validation MSE determined the penalty. Of the two candidates, the smaller penalty was selected for CORAL on all 1,070 participant–map pairs. Parcel rescaling selected 1 on 0/250 deterministic NKI, 112/250 probabilistic NKI and 570/570 Beijing pairs. Unaligned fits selected 1 on 0/250, 23/250 and 230/570 pairs. Among the two candidates, the higher cohort-mean unaligned fixed score used 10 in each dataset. CORAL at 1 had the highest mean test score among the six method–penalty cells in each dataset.

## Selection and uncertainty

The source fit used 2,352 labeled states (stream role 0). Calibration used 2,352 unlabeled target states (role 219). A separate 1,176-step target stream (role 1) supplied each training participant's labeled validation MSE. The held-out person supplied no labels for method-specific ridge selection. Their final recall came from the archived four common test streams (role 61). The MSE averages scored times and the ten delays equally.

- `validation_mapwise` selects separately for every method and input map using the other participants.
- `validation_pooled` selects one penalty per method and held-out participant by averaging the other participants' validation MSE equally over all ten maps.
- `descriptive_best` chooses the highest cohort-average test cell for each method. Its percentile intervals hold those cell choices fixed.
- `test_loo_pooled` chooses the penalty with the higher average test score in the other participants, pooling all ten maps. This reproduces the descriptive comparison while excluding each evaluated participant. The two validation rules instead use separate labeled validation streams on the training participants.

For each participant-excluded rule, 10,000 paired bootstrap draws resampled participants, kept each person's maps and methods together, and repeated selection using the weighted other participants in that draw. Every copy of a held-out identity was excluded from its training group. The `lower` and `upper` columns report these percentile intervals. For the descriptive comparison they condition on the selected cells. The `conditional_lower` and `conditional_upper` columns always hold the observed selections fixed. All intervals condition on these cohorts' maps, streams and candidate settings.

## Files and reproduction

- `recall_cells.csv` gives all 18 fixed method-by-penalty means and intervals.
- `validation_scores.csv` gives labeled validation MSE for every method, penalty, map and participant. `choices.csv` gives the selected penalty and held-out repeat score under each rule.
- `selection_counts.csv` counts participant–map decisions. `performance.csv` and `contrasts.csv` give method scores and paired CORAL minus parcel repeat R², respectively.
- `validation.json` records the streams, input checks and verification against archived unaligned validation scores. `protocol.md` specifies the comparison.

With the benchmark dependencies and prepared source inputs installed, run `python scripts/alignment_penalty_selection.py` from the study root. The command uses the matched-penalty participant file for final test scores. It regenerates labeled validation scores directly from the source datasets and checks the unaligned values against the original grid. It also verifies each held-out penalty choice using explicit donor subsets.
