# Alignment with method-specific ridge selection

The six-candidate sensitivity analysis followed examination of the two-candidate comparison at 1 and 10, where CORAL selected the lower candidate throughout. The wider search reused the same participants, native input maps, validation signals and held-out test signals. For each candidate set, the evaluated participant was excluded from penalty selection.

For a new participant, the relative ridge penalty can be chosen on separate validation signals from other participants, using the same alignment method and input map. This analysis tests six candidates (0.1, 0.3, 1, 3, 10 and 30) across ten maps. Each NKI dataset contains the same 25 participants reconstructed with different tractography. Beijing contributes 57 participants. CORAL uses 1% covariance shrinkage.

| Dataset | Unaligned repeat R² | Parcel rescaling R² | CORAL R² | CORAL minus parcel R² (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| NKI deterministic | 0.0816 | 0.0944 | 0.1075 | 0.0130 (−0.0060, 0.0346) |
| NKI probabilistic | 0.0980 | 0.1253 | 0.1360 | 0.0107 (−0.0136, 0.0417) |
| Beijing | 0.1313 | 0.1974 | 0.2489 | 0.0515 (0.0465, 0.0630) |

All comparisons used held-out repeat scores, averaging ten recall delays within a map and then ten maps within a participant. The intervals use 10,000 paired participant bootstrap samples, repeating penalty selection in each sample and excluding every copy of the evaluated participant from the validation donors.

CORAL selected the lowest tested penalty, 0.1, on 111 of 250 deterministic NKI pairs, 151 of 250 probabilistic NKI pairs and all 570 Beijing pairs. In probabilistic NKI, parcel rescaling selected 3 on 162 of 250 pairs, 1 on 47, and 10 on 41. The comparison ranks methods over these six penalties. The location of an optimum beyond a tested boundary remains unknown.

Among the selected predictions, CORAL had higher covariance with the delayed input than parcel rescaling in all three dataset means. Twice that covariance gain, normalized by the input variance, contributed 0.0364, 0.0338 and 0.0513 R² to CORAL's mean recall advantage in deterministic NKI, probabilistic NKI and Beijing. Higher prediction variance reduced this advantage by 0.0233 and 0.0230 in the NKI datasets. The Beijing variance difference was −0.000035 (95% interval −0.0181 to 0.0109). These direct contrasts compare repeat predictions from independently selected source fits.

## Reproduce

From the study directory, run `python scripts/alignment_penalty_grid.py` with the prepared NKI and Beijing graph inputs. The NKI source and reference paths and output directory are also available as command-line options. The [analysis specification](protocol.md) defines the streams and selection. Original graph inputs retain their providers' licenses.

- `participant_map_scores.csv.gz` contains all 19,260 fixed method–map–participant–penalty records. Input covariance and prediction variance divide each delay's centered moment by that delay's held-out input variance before averaging. Squared bias uses the same normalization.
- `fixed_cells.csv` gives mean validation MSE and repeat R² at each fixed candidate. `choices.csv` records validation-selected penalties and held-out repeat outcomes. `selection_counts.csv` and `map_selection_counts.csv` detail the choices within each dataset and map.
- `performance.csv` and `contrasts.csv` provide method-specific mean recall and paired CORAL-minus-parcel recall differences with selection-aware intervals.
- `selected_moments.csv` uses loss units. Twice the lost input covariance, prediction variance change and squared bias change sum to the difference in repeat error under CORAL minus parcel rescaling, which is the negative of the CORAL repeat recall advantage.
- `validation.json` reports comparisons against 6,420 independently evaluated common-penalty records, a direct donor-set check of all 3,210 selections, and closure of the prediction-moment identity.
