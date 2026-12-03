# Paired NKI tractography comparison

These results use the transfer-selected relative ridge penalties. For both common fixed penalties on every participant and input map, see the [matched-penalty analysis](../matched-penalty-diagnostic/README.md).

The deterministic and probabilistic reconstructions come from the same acquisitions in 25 NKI participants. Each decoder was fitted on the odd diffusion-direction half of the first visit and tested on the odd half of the repeat visit. Input maps, simulation streams and participant identities were paired across reconstructions. The ridge penalty was selected separately within each pipeline and map using the other 24 participants. CORAL used 1% covariance shrinkage. See [the analysis protocol](protocol.md) for the frozen design.

| Ten-map mean, R² units | Deterministic | Probabilistic |
| --- | ---: | ---: |
| Source recall | 0.1924 | 0.1897 |
| Unaligned repeat recall | 0.0821 | 0.0920 |
| Unaligned loss | 0.1103 | 0.0976 |
| Overall displacement | 0.0069 | 0.0083 |
| Regional magnitudes | 0.0249 | 0.0207 |
| Joint changes across regions | 0.0224 | 0.0235 |
| Alignment with source prediction errors | 0.0560 | 0.0451 |
| Repeat recall after parcel alignment | 0.0968 | 0.1139 |
| Repeat recall after CORAL | 0.0813 | 0.0980 |

The measured unaligned loss was 0.0127 R² lower with probabilistic tractography (paired probabilistic minus deterministic difference −0.0127, 95% bootstrap interval −0.0232 to −0.0021). Source-error alignment accounted for 50.8% and 46.2% of the mean loss, respectively. Parcel alignment outperformed CORAL by 0.0155 R² (0.0100 to 0.0210) on deterministic graphs and 0.0159 (0.0123 to 0.0197) on probabilistic graphs. The paired change in this advantage was 0.0004 (−0.0037 to 0.0050). These comparisons describe two reconstructions of the same NKI acquisitions.

## Reproduction

From the study directory, with the study dependencies installed and the original NKI inputs prepared, run:

```sh
python scripts/nki_paired_pipelines.py
python scripts/plot_paired_pipeline.py
```

The analysis reads the checksum-pinned [Kiar v1 archive](https://doi.org/10.5281/zenodo.4041549) at `data/nki/inputs.h5` and the corresponding `data/nki/nki_reference.npz` from `scripts/prepare_nki.py`. Pass `--source` and `--reference` to change their locations. Deterministic replay uses the study results from `results/headline-robustness`, `results/regional-noise` and `results/coral-ten-maps`. The simulation, fitting and alignment use the same study scripts as the native-atlas analysis.

## Outputs

- `participant_map.csv` gives the three frozen-decoder comparisons for each pipeline, participant and input map. The four signed components sum to total loss, equal to source minus repeat R².
- `participant_mean.csv` averages the ten maps within each person, method and pipeline.
- `summary.csv` reports scores, components and component shares at the participant level. Each share is the ratio of cohort means. Interval limits are pointwise 95% percentiles of 10,000 paired participant resamples.
- `contrasts.csv` gives paired method and pipeline differences. The names specify the order of subtraction. For example, a positive `parcel_minus_coral` difference in repeat R² corresponds to a negative difference in total loss.
- `tuning.csv.gz` records every validation mean squared error for each input map and participant. Each participant’s selected penalty in `participant_map.csv` minimizes the average of the other participants’ validation errors.
- `validation.json` records checksums, replay agreement, four-term closure and the independent numerical check.
- `paired_pipeline.pdf` and `paired_pipeline.png` show each participant’s ten-map mean for both pipelines.
