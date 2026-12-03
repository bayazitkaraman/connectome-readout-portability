# Individual repeat-score estimates and a held-out cohort baseline

The cohort-mean and rank comparisons were added after the participant-level errors of the noise controls had been examined.

The outcome is a participant’s measured repeat-scan linear recall R² at the ridge penalty selected on other participants. This exploratory comparison covers ten native input maps for 25 NKI–Rockland and 57 Beijing participants. The question is how closely each estimate tracks the repeat score that was observed.

| Estimate | NKI mean absolute error | Beijing mean absolute error | NKI mean within-map Spearman ρ | Beijing mean within-map Spearman ρ |
| --- | ---: | ---: | ---: | ---: |
| Other participants’ mean repeat R² at the target’s penalty | 0.0545 | 0.0532 | — | — |
| Isotropic noise | 0.1042 | 0.0669 | 0.083 | 0.374 |
| Independent regional noise | 0.0815 | 0.0465 | 0.477 | 0.591 |
| Full spatial second moment | 0.0615 | 0.0289 | 0.748 | 0.731 |

In NKI the regional estimate had an absolute error 0.0269 higher than the cohort baseline (95% paired bootstrap interval 0.0101 to 0.0422). In Beijing it had an error 0.0067 lower (−0.0004 to 0.0161 for baseline minus regional error). For the full spatial estimate the corresponding baseline-minus-spatial differences were −0.0070 in NKI (−0.0183 to 0.0067) and 0.0243 in Beijing (0.0131 to 0.0385).

## What each estimate uses

The cohort baseline excludes the evaluated person and uses the other participants’ observed repeat scores for the same cohort, map, and penalty. All donor decoders were first fitted on their own source scans. Each donor is evaluated on their own independently generated test stream, with identical input on that donor’s source and repeat. Ridge selection uses a separate transfer-validation stream from other participants. The script checks each held-out participant’s archived penalty against the validation losses after removing that participant. The held-out test score contributes only to evaluation.

Nine Beijing maps and all NKI maps had one selected penalty per cohort and map. On Beijing map 12, 55 participants selected 10 and two selected 1. Each baseline uses every other donor at the evaluated person’s penalty. Two donor scores at 10 required scoring the original models again. The simulation also reproduces both of those donors’ archived scores at 1.

Each noise estimate uses the participant’s own source recall, frozen decoder and state differences measured on both scans under the common simulated test input. Isotropic noise uses overall displacement power. Independent regional noise uses regional displacement powers. The full spatial control retains cross-region second moments as well. These three controls characterize the observed graph pair retrospectively. The cohort baseline needs observed repeat scores from the other participants and uses no states from the evaluated person’s repeat to construct its estimate.

## Errors, ranks and uncertainty

Absolute error is the magnitude of the difference between estimated and observed repeat R² for a person and map. The ten-map estimate averages errors within a person, then across participants. A positive `cohort_mae_minus_method` means the method’s error was lower. Counts compare participants’ mean errors across maps.

Spearman’s ρ ranks participants separately within each cohort and map, using average ranks for ties. The aggregate is the arithmetic mean of the ten map-specific correlations. A cohort mean provides no individualized ranking at a fixed map and penalty. Its leave-one-out values also depend mechanically on which observed score is omitted. Rank columns are therefore empty for that baseline.

The 95% intervals are percentile intervals from 10,000 paired participant bootstrap draws (NumPy seed 20261129). Each sampled identity retains all ten maps. In every draw the cohort mean is refitted from the sampled donors, excluding every copy of the evaluated identity, and rank correlations are recomputed. Intervals condition on the selected penalties, input maps, simulated streams and observed participant scores. They describe uncertainty within these cohorts.

## Reproduce

From the study root, run `python scripts/individual_score_comparators.py --use-archived-scores` to reproduce the tables using the released data. Running `python scripts/individual_score_comparators.py` regenerates the two additional donor scores from the native matrices first. Use `--output PATH` for a separate output directory.

- `participant_map.csv` contains all 820 measured scores, estimates and errors with participant, map and penalty identifiers.
- `participants.csv` averages the ten map-specific scores and errors for each of 82 people.
- `summary.csv` reports the four methods for each map and for the ten-map mean, with paired differences, counts and intervals.
- `additional_donor_scores.csv` holds the two original-model repeat scores needed to compare everyone at the evaluated participant’s penalty.
