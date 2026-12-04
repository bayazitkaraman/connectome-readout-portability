# Reproducing the decoder transfer study

The release contains the study scripts, source manifests and derived scores. To inspect the reported results, start with the [figure and table index](../results/README.md). The commands below are for rerunning the analyses from the repository root. The directory names match those used by the study scripts.

Install the study environment and the two extra packages used by the Allen downloader and metadata checks.

```sh
python -m pip install -r benchmark/requirements-study.txt requests h5py
```

## Hangzhou repeat scans

The fetcher retrieves the first two DKT connectomes for each of 30 participants. The score file covers ten input maps. The last check also compares wiring similarity with the NKI and Beijing matrices, which can be prepared using the [data and replay instructions](REPRODUCIBILITY.md).

```sh
python output/JNM-candidate-work/analysis/hangzhou/fetch.py
python output/JNM-candidate-work/analysis/hangzhou/score.py --project .
python output/JNM-candidate-work/analysis/hangzhou/cohort_details.py
python output/JNM-candidate-work/analysis/hangzhou/qa.py --project . --online
```

## Beijing tuning, NKI and Beijing repeat fits, and the worked example

Prepare the upstream structural matrices using the [replay instructions](REPRODUCIBILITY.md). The wider Beijing search uses independent test streams. The case sensitivity repeats validation and evaluation after omitting one participant. The crossed refits compare the effects of changing the simulated stream and changing the measured graph.

```sh
python output/JNM-candidate-work/analysis/beijing/joint_tuning.py --project . --output output/JNM-candidate-work/analysis/beijing
python output/JNM-candidate-work/analysis/beijing/summarize_light_grid.py --output output/JNM-candidate-work/analysis/beijing
python output/JNM-candidate-work/analysis/beijing/check_extreme_case.py --project . --output output/JNM-candidate-work/analysis/beijing
python output/JNM-candidate-work/analysis/beijing-case-review/case_review.py --project .
python output/JNM-candidate-work/analysis/refits/run_refits.py --project-root .
python output/JNM-candidate-work/analysis/figure-example/make_figure_and_example.py --source . --hangzhou output/JNM-candidate-work/analysis/hangzhou --output output/JNM-candidate-work/analysis/figure-example
```

The [baseline replay guide](STUDY_REPLAY.txt) covers the deterministic and probabilistic NKI reconstructions and the original Beijing comparisons.

## Allen Brain Observatory recordings

The fetcher reads the required ranges from the provider’s Visual Coding NWB files and stores the paired fluorescence extracts locally. The 20 independent mice supplied 40 sessions. The recorded responses, the stimulus and the structural matrices are available from the original [data providers](DATA.md). The [mouse analysis guide](../output/JNM-Allen-candidate/analysis/allen/README.md) describes the trial split, phase shifts, within-session reference and participant-level files.

```sh
python output/JNM-Allen-candidate/analysis/allen/fetch_allen.py --mice 20
python output/JNM-Allen-candidate/analysis/allen/fetch_allen.py --verify
python output/JNM-Allen-candidate/analysis/allen/audit_cohort.py
python output/JNM-Allen-candidate/analysis/allen/run_allen.py --project .
python output/JNM-Allen-candidate/analysis/allen/plot_allen.py
```

The plot command also works directly from the released summaries. The [fixed-penalty contrasts](../output/JNM-Allen-candidate/analysis/allen/results/fixed_gain_counts.csv) and [within-session comparison](../output/JNM-Allen-candidate/analysis/allen/results/trial_reference.csv) provide the mouse counts, estimates and paired intervals.
