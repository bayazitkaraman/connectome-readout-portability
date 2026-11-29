# Covariance and parcel alignment on held-out repeat scans

The comparison asks whether whitening the target states and recoloring them with the source covariance improves recall beyond matching each parcel's mean and standard deviation. Both methods used the same 2,352 source training states and 2,352 unlabeled target calibration states. Each transformed four fresh test signals, using the original source decoder and intercept. The covariance method is a target-to-source adaptation of CORAL with 1% shrinkage toward an identity matrix scaled by the domain's mean parcel variance. The [analysis protocol](protocol.md) gives the transformation and the two additional shrinkage settings specified before running the comparison.

| Ten-map mean | NKI (25 participants) | Beijing (57 participants) |
| --- | ---: | ---: |
| Unaligned repeat R² | 0.0821 | 0.1266 |
| Parcel-aligned repeat R² | 0.0968 | 0.1691 |
| CORAL-aligned repeat R² | 0.0813 | 0.1592 |
| CORAL minus parcel R² (paired 95% interval) | −0.0155 (−0.0209 to −0.0101) | −0.0099 (−0.0125 to −0.0073) |
| CORAL minus unaligned R² (paired 95% interval) | −0.0008 (−0.0055 to 0.0038) | 0.0326 (0.0232 to 0.0431) |
| Participants with higher mean recall under CORAL than parcel alignment | 3/25 | 8/57 |
| Maps with higher cohort mean recall under CORAL than parcel alignment | 1/10 | 0/10 |

Participants were averaged equally after taking each person's ten-map mean. Each interval used 10,000 paired resamples of participants. The cohort mean favored parcel alignment at the three shrinkage settings tested. At 0.1%, CORAL minus parcel R² was −0.0191 in NKI and −0.0116 in Beijing. At 10% it was −0.0127 and −0.0078, respectively.

Run `python scripts/coral_ten_maps.py` from the study root after the native-atlas alignment replay has supplied the two matrix files and the archived selection and alignment tables. The [analysis script](../../scripts/coral_ten_maps.py) checks the original source, untouched repeat and parcel-aligned repeat scores for all 820 participant–map pairs.

| File | Contents |
| --- | --- |
| [participant_map.csv](participant_map.csv) | Scores, stream keys and paired differences for each participant, map and covariance shrinkage. Select `shrinkage = 0.01` for the 820 primary comparisons. |
| [participant_mean.csv](participant_mean.csv) | Ten-map averages for each participant and shrinkage. |
| [summary.csv](summary.csv) | Cohort and map estimates, paired intervals and participant counts for the three shrinkage settings. Select `setting = ten_maps` for the cohort averages. |
| [validation.json](validation.json) | Stream and bootstrap settings and largest deviations from the archived scores. |
