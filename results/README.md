# Figures and tables in the paper

For the main result, open the [input-map estimates](headline-robustness/map_portability.csv) and select `setting = mean_ten_maps`. Each cohort has one row. The column `excess_r2` is expected recall under size-matched isotropic noise minus measured repeat-scan recall. A positive value means that noise overestimated portability. The ten maps are averaged within each participant before the cohort mean and 95% interval are calculated. The cohort codes `nki` and `bnu1` refer to NKI–Rockland and Beijing Normal University.

## Main figures

| Figure | Data shown | Plotting code |
| --- | --- | --- |
| [1. Matched noise and measured repeat scans](portability-path/Figure_1.pdf) | Panel **a** uses the [ten input maps and their mean](headline-robustness/map_portability.csv). Panels **b–d** use the [participant scores](portability-path/shift_people.csv) and [cohort summaries](portability-path/shift_summary.csv) on the original map. | [Figure 1 script](../scripts/plot_manuscript_figure.py) |
| [2. Noise controls and individual recall errors](jnm-figures/noise_decomposition.pdf) | [Control-specific losses and decomposition](regional-noise/summary.csv) and [absolute errors averaged within participants](jnm-errors/participants.csv). | [Noise and alignment figures](../scripts/plot_jnm_portability.py) |
| [3. Linear recall across 19 ridge penalties](portability-path/Figure_2.pdf) | [Participant-level visit scores](portability-path/visit_people.csv.gz) and [NKI reconstruction pairs](portability-path/rung_pairs.csv.gz). The NKI technical curves start from the odd-direction half of the first visit. | [Penalty and original-map alignment figures](../scripts/plot_manuscript_extension.py) |
| [4. Parcel and covariance alignment across ten maps](jnm-figures/coral_alignment.pdf) | [Map and individual scores](coral-ten-maps/participant_map.csv) and [paired contrasts](coral-ten-maps/summary.csv) after observing the same 2,352 unlabeled target states. The primary CORAL setting uses 1% covariance shrinkage. | [Alignment figure](../scripts/plot_jnm_portability.py) |

## Main tables

| Table | What it reports | Source |
| --- | --- | --- |
| 1 | Study design. Each row specifies which target information is available, which readout is applied, and how held-out labels are used for scoring. | [Matched-noise and transfer protocol](headline-robustness/protocol.md) · [Calibration protocol](calibration-budget-curve/protocol.md) · [Source-training protocol](source-augmentation/protocol.md) |
| 2 | Individual repeat-score error and within-map rank agreement for the cohort mean and noise controls. Rank agreement is reported for the three controls. | [Estimates, paired differences and intervals](individual-score-comparators/summary.csv) · [Analysis definitions](individual-score-comparators/README.md) |
| 3 | Displacement, trajectory correlation and relative amplitude by replacement graph on the original map. | [Cohort means and pair counts](portability-path/trajectory_summary.csv) · [Trajectory analysis](../scripts/describe_trajectory_pairs.py) |

## Supplementary tables

The CSVs give the estimates at greater precision than the printed tables.

| CSV | Contents | Supporting results |
| --- | --- | --- |
| [S1](supplementary-tables/S1.csv) | Adding an own or another person’s scan to the donor pool at zero and eight target labels. | [Full calibration curves](density-controls/observational/budget_curves.csv) |
| [S2](supplementary-tables/S2.csv) | Association between wiring similarity advantage and gain at eight labels, including density and disjoint-donor controls. | [Unadjusted association](anatomy-advantage/statistics.csv) · [Density and donor controls](density-controls/) |
| [S3](supplementary-tables/S3.csv) | Closest-donor recall and gain when changing edge weights, edge count, reservoir radius or readout penalty. | [Graph-setting comparisons](pipeline-robustness/summary.csv) |
| [S4](supplementary-tables/S4.csv) | Fixed and retuned penalties for donor selection across Beijing graph representations. | [Retuning estimates](pipeline-robustness/retuned_summary.csv) |
| [S5](supplementary-tables/S5.csv) | NKI readouts trained on the first-visit reference, its numerical reruns, or both direction halves. | [Participant-level source-training scores](source-augmentation/people.csv) |
| [S6](supplementary-tables/S6.csv) | Noise-minus-repeat recall across ten input maps and five other graph settings. | [Setting-specific results](headline-robustness/summary.csv) · [Map averages](headline-robustness/map_portability.csv) |
| [S7](supplementary-tables/S7.csv) | Frozen, aligned and label-corrected scores at the same target-state budgets. | [Individual calibration scores](calibration-budget-curve/people.csv) |
| [S8](supplementary-tables/S8.csv) | Graph density, donor selection and the share of excess loss captured by the spatial noise control. | [Cohort and donor summaries](reviewer-context/README.md) · [Ten-map spatial shares](headline-robustness/map_portability.csv) |
| [S9](supplementary-tables/S9.csv) | Recall loss under isotropic noise, regional noise, noise matching the full spatial second moment and the measured repeat. | [Participant-by-map scores](regional-noise/participant_map.csv) · [Paired estimates](regional-noise/summary.csv) |
| [S10](supplementary-tables/S10.csv) | Individual absolute errors under isotropic and regional noise, and the paired reduction in error. | [Participant-by-map errors](jnm-errors/participant_map.csv) · [Map estimates and paired intervals](jnm-errors/summary.csv) |
| [S11](supplementary-tables/S11.csv) | Repeat recall before and after unlabeled alignment, and the paired gain in recall. | [Participant-by-map scores](alignment-ten-maps/participant_map.csv) · [Map estimates and paired intervals](alignment-ten-maps/summary.csv) |
| [S12](supplementary-tables/S12.csv) | Participant-level score estimators compared with the same-penalty cohort mean. | [Complete score, error and rank summaries](individual-score-comparators/summary.csv) |
| [S13](supplementary-tables/S13.csv) | Unlabeled covariance alignment against parcel alignment. | [Participant-level scores at three shrinkage settings](coral-ten-maps/participant_map.csv) · [Intervals and sensitivities](coral-ten-maps/summary.csv) |

Section S9 also reports two checks alongside the table. [NKI visit-code sensitivity](nki-visit-sensitivity/summary.csv) repeats the ten-map comparison after excluding the uncertain visit code. [Beijing Schaefer-200 results](schaefer200-repeat/summary.csv) give the one-map comparison in the same 57 Beijing participants.

## Supplementary figures and supporting analyses

[Figure S1](portability-path/Figure_3.pdf) shows the original-map alignment scores. [Figure S2](calibration-budget-curve/Figure_4.pdf) shows recall across target calibration budgets. These plots and the Figure 3 penalty path retain their original archive filenames.

The [parcel-only alignment figure](jnm-figures/alignment_maps.pdf) and its [participant averages](alignment-ten-maps/participant_mean.csv) are also available. The four signed loss contributions are available directly in the general benchmark for [NKI](cli-state-nki/state_pairs.csv) and [Beijing](cli-state-beijing/state_pairs.csv) on the original map in both directions. [Definitions and own-data instructions](../benchmark/README.md#read-the-four-contributions-to-recall-loss)

The archive also contains [donor comparisons](pipeline-robustness/task_comparison_summary.csv), [donor selection by graph representation](pipeline-robustness/retuned_summary.csv), [fitted-score repeatability, three-lag product recall and further controls](FINAL_RESULTS_SUMMARY.md). To regenerate the results from the source matrices, follow the [reproduction guide](../docs/REPRODUCIBILITY.md).
