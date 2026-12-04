# Beijing alignment on an extended ridge grid

The comparison uses all 57 Beijing participants and ten native-atlas maps. Each procedure selected ridge on other participants. The jointly tuned procedure could also select CORAL covariance shrinkage. A percentile interval with 10,000 participant draws repeats selection in each draw. The primary outcomes use four fresh input streams per target. The same participants, scans, maps, source training and target calibration are used as in v0.5.1.

| Procedure | Mean fresh repeat R² | CORAL minus tuned parcel R² (95% interval) | Participants with a positive difference |
|---|---:|---:|---:|
| Unaligned, wide grid | 0.1312 | — | — |
| Parcel rescaling, wide grid | 0.1977 | — | — |
| CORAL 1%, original six penalties | 0.2493 | 0.0516 (0.0467, 0.0630) | 56/57 |
| CORAL 0.1%, wide grid | 0.2489 | 0.0512 (−0.0938, 0.1207) | 56/57 |
| CORAL 1%, wide grid | 0.2793 | 0.0816 (0.0523, 0.1064) | 56/57 |
| CORAL 10%, wide grid | 0.2718 | 0.0741 (0.0700, 0.0844) | 57/57 |
| CORAL jointly tuned, wide grid | 0.2492 | 0.0515 (−0.0932, 0.1207) | 56/57 |

The wider grid had 20 ridge candidates from 10⁻⁸ to 30. Under each of the three fixed CORAL shrinkages, none of the 570 participant–map decisions selected the lightest candidate. Across fixed cells, both average donor validation MSE and fresh mean repeat R² were best at ridge 0.001, 0.003, and 0.01 for shrinkages 0.1%, 1%, and 10%, respectively. Each validation fold selected one setting for its own map. For joint tuning, validation selected 0.1% covariance shrinkage in 426 participant–map decisions, 1% in 144 and 10% in zero.

The jointly tuned gain had a participant median of 0.1058 R². One participant had a ten-map mean difference of −2.8789 R². With this participant held out of validation, the selected model on map 11 used ridge 0.0003 and 0.1% shrinkage. Its fresh repeat R² was −15.4066, compared with 0.0094 for parcel rescaling. An independent direct calculation from all individual predictions reproduced these scores. All participants remain in every primary comparison. These observations distinguish the strong mean gain at 1% shrinkage from the imprecise gain under joint tuning.

The script reproduced all 10,260 shared Beijing method, participant, map and ridge cells, including the original validation MSE, repeat R², prediction variance, input covariance and squared bias. The maximum absolute discrepancy was 4.4 × 10⁻¹⁴. It also reproduced the published six-candidate paired gain on the original streams (0.05145, 95% interval 0.04649 to 0.06303). On those streams, joint tuning gave 0.05136 (−0.09662 to 0.12103).

## Reproduction

With the study software environment and Beijing matrices available, run from this directory:

```text
python -B joint_tuning.py --project PATH_TO_PROJECT --output .
python -B summarize_light_grid.py --output .
python -B check_extreme_case.py --project PATH_TO_PROJECT --output .
```

The project path must contain the original scripts, v0.5.1 alignment-grid results, and the fetched Beijing input matrices. The default project path also works in the working directory layout. Pass `--reuse` to skip the simulation and re-run selection, checks, and bootstrap using `candidate_scores.csv.gz`.

`protocol.md` records the design. `estimates.csv` contains the bootstrap results, `choices.csv` records held-out choices, and `fixed_cells.csv` provides the complete curves. The figure zooms in on ridge 0.0003 to 0.3. Its intervals are paired participant intervals with retuning. `participant_summary.csv` and `participant_contrasts.csv` give differences after averaging the ten maps within each person, and `direct_case_check.csv` checks the extreme predictions. The published and fresh stream IDs and archive agreement checks are in `verification.json`.
