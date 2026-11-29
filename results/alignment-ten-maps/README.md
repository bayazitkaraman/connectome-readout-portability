# Unlabeled parcel alignment across ten spatial input maps

This analysis compares each participant's source-trained decoder on the measured repeat before and after parcel alignment. It covers 25 NKI participants and 57 Beijing BNU1 participants. NKI uses the odd diffusion-direction half at each visit. Beijing uses both whole-scan visits. The ten native-atlas input maps have keys 10 through 19, with eight driven regions and 75 readout regions per map. Map 10 is the original comparison.

For each participant and map, the source training stream supplies 2,352 labeled examples. A separate stream supplies 2,352 unlabeled repeat-scan states to estimate the target parcel means and population standard deviations. The transformation matches these to the corresponding source training moments, with constant parcels assigned their source training mean. Both conditions apply the same source-trained ridge weights and intercept to four fresh 512-step test signals. The relative ridge penalty for each map and participant comes from the archived selection on other participants. The endpoint is the mean of the ten delay-specific recall scores.

| Cohort | Frozen repeat R² | Aligned repeat R² | Mean paired gain (95% interval) | People whose average improved | Maps with positive cohort mean gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| NKI | 0.0821 | 0.0968 | 0.0147 (0.0090 to 0.0205) | 21/25 | 9/10 |
| Beijing | 0.1266 | 0.1691 | 0.0425 (0.0339 to 0.0524) | 57/57 | 10/10 |

The ten-map summary first averages scores within each participant and then averages participants. Percentile intervals use 10,000 paired participant-bootstrap draws, conditional on the maps, selected penalties and input streams. On NKI map 14 the mean difference was −0.0083 (−0.0327 to 0.0139).

From the study root, run `python scripts/alignment_ten_maps.py` with the native input pairs, the archived headline scores and input maps, and the original alignment results available. The script checks all 820 participant-map frozen and source scores against the headline archive, and checks the reproduced alignment scores and stream assignments for all 82 participants on the original map.

- `participant_map.csv` contains the scores and settings for each participant and map.
- `participant_mean.csv` gives the means across maps for each person.
- `summary.csv` gives the cohort estimates for each map and across all ten, including paired gain intervals and ratios of mean repeat to mean source recall.
- `validation.json` records the analysis settings and numerical agreement with the archived comparisons.
