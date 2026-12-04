# Decoder transfer results

The connectome estimates average ten maps within each participant. In the Allen recording analysis each of 20 mice supplies one pair of sessions. A positive signed loss means accuracy fell from the source to the repeat. [Replay the analyses](../docs/FINAL_STUDY_REPLAY.md)

## Figures and comparisons in v0.6.0

| Figure or comparison | Underlying results |
| --- | --- |
| Figure 1. Repeat recall across six penalties in four connectome datasets | [Figure](../output/JNM-candidate-work/analysis/figure-example/recall_by_penalty_external.png) · [Fixed penalties](../output/JNM-candidate-work/analysis/figure-example/fixed_penalty_recall_external.csv) · [Separate tuning](../output/JNM-candidate-work/analysis/figure-example/selected_penalty_recall_external.csv) |
| Figure 2. Signed loss terms at common penalties in NKI and Beijing | [Figure](matched-penalty-diagnostic/matched_penalty.pdf) · [Means and paired intervals](matched-penalty-diagnostic/summary.csv) · [Plotting script](../scripts/plot_matched_penalty_diagnostic.py) |
| Figure 3. Movie frame decoding across sessions in mouse visual cortex | [Figure](../output/JNM-Allen-candidate/analysis/allen/allen_recorded.png) · [Mouse-level fixed-penalty scores](../output/JNM-Allen-candidate/analysis/allen/results/mouse_fixed.csv) · [Separate tuning](../output/JNM-Allen-candidate/analysis/allen/results/mouse_selected.csv) · [Within-session comparison](../output/JNM-Allen-candidate/analysis/allen/results/trial_reference.csv) |
| Wide and jointly tuned Beijing grids | [Estimates](../output/JNM-candidate-work/analysis/beijing/estimates.csv) · [Case sensitivity](../output/JNM-candidate-work/analysis/beijing-case-review/README.md) |
| Repeatability across independent stream families | [Agreement estimates](../output/JNM-candidate-work/analysis/refits/agreement.csv) |
| Hangzhou external cohort | [Participant-level scores](../output/JNM-candidate-work/analysis/hangzhou/fixed_participant_scores.csv.gz) · [Paired contrasts](../output/JNM-candidate-work/analysis/hangzhou/contrasts.csv) |
| Worked example of the four terms | [Beijing scan pair](../output/JNM-candidate-work/analysis/figure-example/participant_example.csv) |

## Baseline figures in v0.5.1

| Figure | Files |
| --- | --- |
| 1. Four signed terms at common ridge penalties | [Figure](matched-penalty-diagnostic/matched_penalty.pdf) · [Estimates and paired intervals](matched-penalty-diagnostic/summary.csv) · [Plotting script](../scripts/plot_matched_penalty_diagnostic.py) |
| 2. Signed loss contributions before and after alignment at transfer-selected penalties | [Figure](aligned-loss-diagnostic/diagnostic_alignment.pdf) · [Results and definitions](aligned-loss-diagnostic/README.md) · [Plotting script](../scripts/plot_aligned_loss_diagnostic.py) |
| 3. Matched noise and measured repeat recall | [Figure](portability-path/Figure_1.pdf) · [Ten-map estimates](headline-robustness/map_portability.csv) · [Plotting script](../scripts/plot_manuscript_figure.py) |
| 4. Linear recall across 19 ridge penalties | [Figure](portability-path/Figure_2.pdf) · [Participant and technical comparisons](portability-path/README.md) |
| 5. Parcel and covariance alignment | [Figure](jnm-figures/coral_alignment.pdf) · [CORAL estimates](coral-ten-maps/README.md) |

## Baseline tables in v0.5.1

| Table | What it reports | Source |
| --- | --- | --- |
| 1 | Study design. Each row specifies which target information is available, which readout is applied, and how held-out labels are used for scoring. | [Matched-noise and transfer protocol](headline-robustness/protocol.md) · [Calibration protocol](calibration-budget-curve/protocol.md) · [Source-training protocol](source-augmentation/protocol.md) |
| 2 | Mean held-out recall by method at fixed penalties and with separate validation of two or six candidates. | [Fixed estimates](alignment-penalty-selection/recall_cells.csv) · [Two-candidate validation](alignment-penalty-selection/README.md) · [Six-candidate validation](alignment-penalty-grid/README.md) |
| 3 | Individual repeat-score error and within-map rank agreement for the cohort mean and noise controls. Rank agreement is reported for the three controls. | [Estimates, paired differences and intervals](individual-score-comparators/summary.csv) · [Analysis definitions](individual-score-comparators/README.md) |
| 4 | Displacement, trajectory correlation and relative amplitude by replacement graph on the original map. | [Cohort means and pair counts](portability-path/trajectory_summary.csv) · [Trajectory analysis](../scripts/describe_trajectory_pairs.py) |

## Baseline supplementary tables in v0.5.1

Use jnm-diagnostic-tables/ for Tables S1–S19 in the accompanying paper. The separate supplementary-tables/ directory retains the tables and numbering of the public v0.4.0 release.

| CSV | Contents | Supporting results |
| --- | --- | --- |
| [S1](jnm-diagnostic-tables/S1.csv) | Signed loss contributions and changes with alignment at transfer-selected penalties. | [Native matched terms](aligned-loss-diagnostic/README.md) |
| [S2](jnm-diagnostic-tables/S2.csv) | Constant-state regions and wiring similarity. | [Participant summaries](aligned-loss-diagnostic/README.md) |
| [S3](jnm-diagnostic-tables/S3.csv) | Measured and expected terms under planted disturbances. | [Synthetic design and checks](planted-loss-diagnostic/README.md) |
| [S4](jnm-diagnostic-tables/S4.csv) | Paired deterministic and probabilistic NKI tractography. | [Comparisons and protocol](nki-paired-pipelines/README.md) |
| [S5](jnm-diagnostic-tables/S5.csv) | NKI readouts trained on the first-visit reference, its numerical reruns, or both direction halves. | [Participant-level source-training scores](source-augmentation/people.csv) |
| [S6](jnm-diagnostic-tables/S6.csv) | Noise-minus-repeat recall across ten input maps and five other graph settings. | [Setting-specific results](headline-robustness/summary.csv) · [Map averages](headline-robustness/map_portability.csv) |
| [S7](jnm-diagnostic-tables/S7.csv) | Frozen, aligned and label-corrected scores at the same target-state budgets. | [Individual calibration scores](calibration-budget-curve/people.csv) |
| [S8](jnm-diagnostic-tables/S8.csv) | Graph density, correct first-scan matches and the share of excess loss captured by the spatial noise control. | [Cohort context](cohort-context/README.md) · [Ten-map spatial shares](headline-robustness/map_portability.csv) |
| [S9](jnm-diagnostic-tables/S9.csv) | Recall loss under isotropic noise, regional noise, noise matching the full spatial second moment and the measured repeat. | [Participant-by-map scores](regional-noise/participant_map.csv) · [Paired estimates](regional-noise/summary.csv) |
| [S10](jnm-diagnostic-tables/S10.csv) | Individual absolute errors under isotropic and regional noise, and the paired reduction in error. | [Participant-by-map errors](jnm-errors/participant_map.csv) · [Map estimates and paired intervals](jnm-errors/summary.csv) |
| [S11](jnm-diagnostic-tables/S11.csv) | Repeat recall before and after unlabeled alignment, and the paired gain in recall. | [Participant-by-map scores](alignment-ten-maps/participant_map.csv) · [Map estimates and paired intervals](alignment-ten-maps/summary.csv) |
| [S12](jnm-diagnostic-tables/S12.csv) | Participant-level score estimators compared with the same-penalty cohort mean. | [Complete score, error and rank summaries](individual-score-comparators/summary.csv) |
| [S13](jnm-diagnostic-tables/S13.csv) | Unlabeled covariance alignment against parcel alignment. | [Participant-level scores at three shrinkage settings](coral-ten-maps/participant_map.csv) · [Intervals and sensitivities](coral-ten-maps/summary.csv) |
| [S14](jnm-diagnostic-tables/S14.csv) | Frozen source and repeat recall, signed loss contributions and shares for each alignment at fixed α = 1 and 10. | [Matched-penalty methods](matched-penalty-diagnostic/README.md) |
| [S15](jnm-diagnostic-tables/S15.csv) | Four signed contributions and total differences across methods at the two fixed penalties. | [Participant-level estimates](matched-penalty-diagnostic/participant_mean.csv) · [Paired penalty contrasts](matched-penalty-diagnostic/penalty_contrasts.csv) |
| [S16](jnm-diagnostic-tables/S16.csv) | Repeat recall after method-specific penalty selection, including independent mapwise/pooled validation and descriptive comparisons. | [Choices, paired intervals and definitions](alignment-penalty-selection/README.md) |
| [S17](jnm-diagnostic-tables/S17.csv) | Source-error term from lost input covariance, source-prediction coupling and mean-error coupling. | [Exact moments and normalization](prediction-moments/README.md) |
| [S18](jnm-diagnostic-tables/S18.csv) | Total recall loss from lost input covariance, prediction-variance change and squared mean-error change. Includes direct repeat-prediction contrasts at method-specific penalties. | [Exact moment data](prediction-moments/README.md) · [Selected repeat predictions](prediction-moments/selected_contrast_summary.csv) · [Dependence between comparisons](jnm-diagnostic-tables/paired_rank_dependence.csv) |
| [S19](jnm-diagnostic-tables/S19.csv) | Repeat recall and prediction-moment differences after validation across six relative ridge penalties. | [Performance and intervals](alignment-penalty-grid/performance.csv) · [Penalty counts](alignment-penalty-grid/selection_counts.csv) · [Direct prediction moments](alignment-penalty-grid/selected_moments.csv) |

Section S9 also reports two checks alongside the table. [NKI visit-code sensitivity](nki-visit-sensitivity/summary.csv) repeats the ten-map comparison after excluding the uncertain visit code. [Beijing Schaefer-200 results](schaefer200-repeat/summary.csv) give the one-map comparison in the same 57 Beijing participants.

## Additional baseline figures and analyses

[Figure S3](nki-paired-pipelines/paired_pipeline.pdf) shows the paired NKI tractography comparisons. [Plotting script](../scripts/plot_paired_pipeline.py)

[Figure S1](portability-path/Figure_3.pdf) shows the original-map alignment scores. [Figure S2](calibration-budget-curve/Figure_4.pdf) shows recall across target calibration budgets. These plots and the Figure 4 penalty path retain their original archive filenames.

The [parcel-only alignment figure](jnm-figures/alignment_maps.pdf) and its [participant averages](alignment-ten-maps/participant_mean.csv) are also available. The four signed loss contributions are available directly in the general benchmark for [NKI](cli-state-nki/state_pairs.csv) and [Beijing](cli-state-beijing/state_pairs.csv) on the original map in both directions. [Definitions and own-data instructions](../benchmark/README.md#read-the-four-contributions-to-recall-loss)

The archive also contains [donor comparisons](pipeline-robustness/task_comparison_summary.csv), [donor selection by graph representation](pipeline-robustness/retuned_summary.csv), [fitted-score repeatability, three-lag product recall and further controls](FINAL_RESULTS_SUMMARY.md). To regenerate the results from the source matrices, follow the [reproduction guide](../docs/REPRODUCIBILITY.md).
