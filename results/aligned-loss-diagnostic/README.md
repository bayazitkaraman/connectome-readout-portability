# Where recall is lost before and after alignment

These results use the transfer-selected relative ridge penalties. For both common fixed penalties on every participant and input map, see the [matched-penalty analysis](../matched-penalty-diagnostic/README.md).

The four contributions describe the loss of a fixed decoder on the observed source and repeat states. Every method used the same source training data, weights, intercept, test signals and source residuals. Parcel alignment and target-to-source CORAL (1% shrinkage) used the same separate 2,352 unlabeled target calibration states. Each of the 25 NKI–Rockland and 57 Beijing participants contributed ten native input maps.

## Results

| Mean unaligned loss in R² units | NKI | Beijing |
| --- | ---: | ---: |
| Overall displacement | 0.0069 | 0.0090 |
| Regional magnitude | 0.0249 | 0.0330 |
| Joint changes | 0.0224 | 0.0185 |
| Source-error alignment | 0.0560 | 0.0139 |
| Total | 0.1103 | 0.0745 |

Before alignment, source-error alignment accounted for 50.8% of mean NKI loss (paired participant-bootstrap 95% interval 46.0–54.4%). Regional magnitude accounted for 44.3% in Beijing (39.4–49.4%). Panel (a) of the figure gives the signed contributions in R² units. Panels (b) and (c) show how much each contribution fell following parcel alignment and CORAL. Panel (d) compares the residual contributions under CORAL and parcel alignment. A positive difference in panel (d) favors parcel alignment.

| CORAL loss minus parcel-aligned loss in R² units | NKI | Beijing |
| --- | ---: | ---: |
| Overall displacement | −0.0010 | −0.0005 |
| Regional magnitude | −0.0045 | −0.0004 |
| Joint changes | 0.0111 | 0.0008 |
| Source-error alignment | 0.0099 | 0.0100 |
| Total | 0.0155 | 0.0099 |

In Beijing, the difference in the source-error term was 0.0100 R² (0.0082–0.0117), close to the total difference of 0.0099. In NKI, covariance alignment reduced the two magnitude terms further, while increasing the joint and source-error terms. All terms refer to the readout being evaluated. They do not separate acquisition, reconstruction and biological effects.

## Constant states and wiring similarity

A constant parcel had zero range in the source training stream or the unlabeled target calibration stream, counted separately. The NKI repeat average was 7.232 of 75 parcels and the largest count was 37. Sixty-four of the 250 participant–map pairs had 15 or more such parcels at one or both visits. The Beijing repeat average was 0.539 and the maximum was 13. For an exploratory subgroup, the larger of the two counts on each map was averaged across a person's ten maps. Eleven NKI participants and 55 Beijing participants averaged two or fewer constant parcels. Mean unaligned loss was 0.0940 R² in the NKI subgroup. Its four shares were 7.2%, 22.2%, 20.0% and 50.6%. Constancy is measured in the simulated readout stream for the specified input map. It does not establish that an anatomical region was isolated.

Wiring similarity is the within-person Pearson correlation between the raw source and repeat graphs over all 3,403 undirected off-diagonal weights, including zeros. Each participant supplies one value. Across participants, its Spearman correlation with ten-map mean unaligned loss was −0.924 (95% interval −0.965 to −0.816) in NKI and −0.332 (−0.545 to −0.073) in Beijing.

## Reproduction and files

From the study root, use the environment listed in `benchmark/requirements-study.txt` and the native matrices and original ten-map reference tables prepared by the study replay. Run `python scripts/aligned_loss_diagnostic.py` and `python scripts/plot_aligned_loss_diagnostic.py`. The figure command can run from the included summary table alone.

- `participant_map.csv` gives all four terms, measured total loss, source and target R², and constant counts for the three methods on each of 820 participant–map pairs.
- `participant_mean.csv` averages the ten maps within participants for each method.
- `summary.csv` reports signed mean R² contributions and paired contrasts. For each method, percentages divide the mean term by the mean total loss. `n_negative_people` counts participants whose ten-map mean contribution or paired contrast was below zero. A negative increment offsets some loss. Shares are omitted for differences between methods.
- `constant_counts.csv` summarizes source, target and maximum-of-two counts across participant–map pairs. `wiring_people.csv` links per-person counts, subgroup inclusion, wiring similarity and unaligned losses. `wiring_summary.csv` and `subgroup_summary.csv` give the association and subgroup estimates.
- `validation.json` records maximum deviations from archived score and component tables, and the numerical closure error.
- `diagnostic_alignment.pdf` and `diagnostic_alignment.png` show means and pointwise paired 95% intervals. All intervals use 10,000 participant resamples within cohort (seed 20261129), retaining all ten maps and all methods per person. Shares and rank correlations are recomputed in each draw.

For a given method, total loss is source minus repeat R². For each contrast named `A_minus_B`, a term is its contribution under A minus its contribution under B. Summing this contrast over terms gives B's recall minus A's recall. Percentages may differ from sums of rounded entries. The three methods are descriptive comparisons at the previously selected penalties and fixed streams.

