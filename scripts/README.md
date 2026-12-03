# Study analysis scripts

The replay and figure numbers below apply to the public v0.4.0 study. For the accompanying paper, use the [current figure and table index](../results/README.md) and [supplementary replay instructions](../docs/STUDY_REPLAY.txt).

The paper asks whether noise on a first-scan reservoir predicts how a frozen decoder will perform on a measured repeat. The scripts below reproduce the comparisons in the paper. To run them together from the source matrices, use the study replay. It stages the inputs, runs the scripts in dependency order and checks the regenerated results. [Reproduction guide](../docs/REPRODUCIBILITY.md) · [Paper figures and tables](../results/README.md)

## Main comparison and sensitivity analyses

| Question | Analysis code | Output to inspect |
| --- | --- | --- |
| How much does isotropic noise overestimate repeat recall across ten input maps? | [Fit and score each map and graph setting](headline_robustness.py) · [Average maps within participants](summarize_map_portability.py) | [Map and cohort estimates](../results/headline-robustness/map_portability.csv) |
| What changes when noise is matched to each region separately? | [Regional noise and spatial loss decomposition](regional_noise.py) | [Participant-by-map results](../results/regional-noise/participant_map.csv) · [Paired intervals](../results/regional-noise/summary.csv) |
| How accurately does each noise control estimate a participant's recall? | [Individual signed and absolute errors](jnm_error_analysis.py) | [Errors per person and map](../results/jnm-errors/participant_map.csv) · [Cohort and map estimates](../results/jnm-errors/summary.csv) |
| How do the three noise controls compare with an other-participant mean at the same penalty? | [Individual score comparisons and within-map ranks](individual_score_comparators.py) | [Cohort and map summaries](../results/individual-score-comparators/summary.csv) |
| How does target-to-source CORAL compare with parcel alignment at the same unlabeled budget? | [Covariance and parcel alignment](coral_ten_maps.py) | [Primary comparison and two shrinkage sensitivities](../results/coral-ten-maps/README.md) |
| How much does alignment with unlabeled target states improve repeat recall across ten maps? | [Ten-map parcel alignment](alignment_ten_maps.py) | [Frozen and aligned recall per person and map](../results/alignment-ten-maps/participant_map.csv) · [Paired gains and retention](../results/alignment-ten-maps/summary.csv) |
| How sensitive is the NKI result to the uncertain second-visit label? | [Exclude the participant from evaluation and tuning](nki_visit_sensitivity.py) | [Full and restricted samples](../results/nki-visit-sensitivity/summary.csv) |
| Does the isotropic overestimate persist with a different atlas? | [Score one Schaefer-200 input map in Beijing](schaefer200_repeat.py) | [Alternate-atlas estimate](../results/schaefer200-repeat/summary.csv) |
| What does changing the readout penalty do? | [Between-visit and other-person comparisons](run_visit_portability_path.py) · [Numerical reruns and direction halves](run_rung_portability_path.py) | [Source and target scores along the penalty path](../results/portability-path/path_summary.csv) |
| Can unlabeled target states, labeled target states, or a second source reconstruction recover recall? | [Parcelwise alignment](unlabeled_parcel_alignment.py) · [Label budget](calibration_budget_curve.py) · [First-visit training](source_augmentation.py) | [Alignment](../results/portability-baseline/summary.csv) · [Calibration](../results/calibration-budget-curve/summary.csv) · [Source training](../results/source-augmentation/summary.csv) |

## Figures

The plotting scripts read the archived score tables. Run these commands in a working copy with the study environment installed to regenerate the four main figures and two supplementary figures in PDF and PNG format.

```sh
python scripts/plot_manuscript_figure.py
python scripts/plot_jnm_portability.py --out results/jnm-figures
python scripts/plot_jnm_portability.py --out results/jnm-figures --figure coral
python scripts/plot_manuscript_extension.py
python scripts/plot_calibration_budget.py
```

The first command draws Figure 1. The next two draw Figure 2, an additional parcel-only figure, and the CORAL comparison in Figure 4. The final commands generate Figures 3, S1 and S2. [Figure filenames and data](../results/README.md)

## Reuse with another cohort

For a new dataset, use the `benchmark` command with aligned matrices. The `--state-comparisons` option returns frozen same-person source and repeat scores, four signed contributions to recall loss and the effect of parcel alignment. The independent study implementation checks these contributions on the forward original-map comparison. The CORAL and score-comparator scripts reproduce the ten-map study analyses. [Input schema and output columns](../benchmark/README.md) · [Regional-noise calculation](regional_noise.py) · [Independent check](verify_cli_state_comparisons.py)
