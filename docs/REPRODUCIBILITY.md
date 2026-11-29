# Reproduce the repeat-connectome study

The study replay starts from the NKI and Beijing structural connectomes and regenerates the reported analyses in a new directory. To inspect the numbers immediately, open the archived tables. To try the method on fictional participants, use the short example on the repository home page. [Figure and table index](../results/README.md) · [Synthetic example](../README.md#run-the-synthetic-example)

## Set up Python

The verified interpreter is Python 3.10.19. From the repository root, create an environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux. Then install the study dependencies and run the tests.

```sh
python -m pip install -r benchmark/requirements-study.txt
python -m unittest discover -s benchmark/tests -v
```

## Run the full replay

Choose a new output directory. To fetch the study inputs from the providers and run the analyses, use

```sh
python -m benchmark.reproduce replay --fetch
```

If you already have the verified inputs, use this command instead. Replace `/path/to/data` with the directory containing `nki/` and `replication_candidates/`. The data guide lists the necessary files and their sources. [Input files and checksums](DATA.md)

```sh
python -m benchmark.reproduce replay --data-root /path/to/data
```

Both routes check the graph inputs, fit and score the readouts, and write outputs under `replay/results/`. The replay includes the ten-map alignment and individual-error analyses, the regional-noise control, the NKI visit-label sensitivity, the one-map Beijing Schaefer-200 comparison, the four main figures and both supplementary figures. It also reproduces the penalty paths, nonlinear recall, technical comparisons and calibration analyses. The earlier calibration scores are supplied as references for the budget-matched linear pooled decoder. [Scripts by study question](../scripts/README.md) · [Exact sequence of analysis calls](../benchmark/reproduce.py)

## Reproduce the ten-map comparisons

Download [release v0.4.0](https://github.com/bayazitkaraman/connectome-readout-portability/releases/tag/v0.4.0) and extract the supplementary code and data ZIP or the source archive. From its root directory, run the following commands to reproduce the individual-error and same-penalty cohort comparisons and to redraw Figures 2 and 4 from the archived scores.

```sh
python scripts/jnm_error_analysis.py
python scripts/individual_score_comparators.py --use-archived-scores
python scripts/plot_jnm_portability.py --out results/jnm-figures
python scripts/plot_jnm_portability.py --out results/jnm-figures --figure coral
```

When the prepared native matrices are available, the following commands reproduce parcel alignment, compare it with target-to-source CORAL and regenerate the additional same-penalty donor scores used by the cohort baseline. The matrix files are `data/nki/nki_reference.npz` and `data/replication_candidates/corr/bnu1_dkt_retest.npz`. The scripts use the original source and repeat scores, fitted penalties and archived maps and check all 820 participant–map identifiers. Run the CORAL plotting command again to redraw Figure 4. [Parcel alignment](../results/alignment-ten-maps/README.md) · [CORAL settings and checks](../results/coral-ten-maps/README.md) · [Baseline and rank definitions](../results/individual-score-comparators/README.md)

```sh
python scripts/alignment_ten_maps.py
python scripts/coral_ten_maps.py
python scripts/individual_score_comparators.py
```

## Check the output

A successful full run writes `replay/replay_verification.json`. It checks the 33 earlier tables plus 13 tables for parcel alignment, individual errors, the cohort baseline and the CORAL comparison. The table comparisons check identifiers, counts, estimates and intervals. In the earlier replay, all 33 tables passed and the largest absolute difference across 125 checked columns was below 1.4 × 10⁻¹². The public-source input route was separately checked against the NKI source and 342 Beijing edge lists at three atlas scales. The subsequent analyses were run with verified local matrices and archived reference tables. [Validation record](../benchmark/validation.json) · [Numerical results](../results/FINAL_RESULTS_SUMMARY.md)

For a separate test of the general-purpose command, use the prepared native matrices from the replay. The verification commands compare forward other-person transfer scores with the study archive.

```sh
python -m benchmark replay/data/nki/nki_reference.npz nki-results --half odd --state-comparisons
python -m benchmark.verify_archive nki-results nki
python -m benchmark replay/data/replication_candidates/corr/bnu1_dkt_retest.npz beijing-results --state-comparisons
python -m benchmark.verify_archive beijing-results bnu1
```

The fresh-install check covered all 600 NKI and 3,192 Beijing forward other-person scores. Both source and target graphs received the same test inputs. The full replay also compares the state scores against the separate study implementation for the 82 forward same-person comparisons. [Benchmark output definitions](../benchmark/README.md) · [State comparison check](../scripts/verify_cli_state_comparisons.py)

From the release directory, `python scripts/verify_cli_state_comparisons.py --regional` checks that the four diagnostic terms sum to the observed recall loss for all 164 same-person forward and reverse scan comparisons. It also compares each contribution with the independent regional-noise analysis for 82 forward pairs on the original map. When regenerating the study from scratch, run this check after `scripts/regional_noise.py`. For other input matrices use `python -m benchmark INPUT.npz OUTPUT --state-comparisons`. [Reading the four contributions](../benchmark/README.md#read-the-four-contributions-to-recall-loss)

## Cohort age summary

To regenerate the NKI age summary, obtain the public Rockland imaging index from the linked sources. From the prepared replay directory, run `python scripts/reviewer_context.py --nki-age-index /path/to/aws_links.csv`. The script checks the provider hash, matches the baseline diffusion and T1 ages, and exports cohort aggregates. [Age sources and checksum](../results/density-controls/age_sources.md) · [Cohort and donor summaries](../results/reviewer-context/README.md)
