# A test–retest diagnostic for decoder transfer

This toolbox measures how a decoder’s accuracy changes when its fitted weights are applied to a second visit. Four signed terms account for the loss in terms of overall state displacement, differences in displacement magnitude across regions or cells, joint changes, and the interaction between the change in prediction and the original errors. The human analyses simulate recall on measured structural connectomes using conn2res. The Allen analysis uses recorded activity from the same cells on two days. [Diagnostic and synthetic example](benchmark/README.md) · [Simulation code](vendor/README.md)

[Download v0.6.0](https://github.com/bayazitkaraman/connectome-readout-portability/releases/tag/v0.6.0) · [Use your own repeat scans](benchmark/README.md#run-your-own-repeat-scan-data) · [Explore the results](results/README.md) · [Reproduce the study](docs/FINAL_STUDY_REPLAY.md)

## Alignment across repeat structural connectomes

Ten input maps were tested in three cohorts. The deterministic and probabilistic NKI reconstructions use the same paired scans from 25 participants. Beijing and Hangzhou contribute 57 and 30 participants respectively. At a common ridge penalty of 1, covariance alignment (CORAL) gave higher mean repeat recall than parcel rescaling in all four datasets. At 10, parcel rescaling gave higher recall throughout. The table gives held-out results when each method’s penalty was chosen separately from six candidates using other participants. CORAL used 1% covariance shrinkage. [Fixed and tuned comparisons](output/JNM-candidate-work/analysis/figure-example) · [Hangzhou participant results](output/JNM-candidate-work/analysis/hangzhou)

| Dataset | Parcel rescaling R² | CORAL R² | CORAL minus parcel R² (paired 95% interval) |
| --- | ---: | ---: | ---: |
| NKI, deterministic | 0.0944 | 0.1075 | 0.0130 (−0.0060 to 0.0346) |
| NKI, probabilistic | 0.1253 | 0.1360 | 0.0107 (−0.0136 to 0.0417) |
| Beijing | 0.1974 | 0.2489 | 0.0515 (0.0465 to 0.0630) |
| Hangzhou | 0.1764 | 0.2300 | 0.0537 (0.0391 to 0.0639) |

On fresh Beijing test streams, a wider ridge search gave a CORAL advantage of 0.0816 R² at 1% covariance shrinkage. When validation could also select shrinkage, the median gain was 0.106 R² and one participant lost 2.88. All 57 participants contributed to the primary results. [Wider penalty grid](output/JNM-candidate-work/analysis/beijing/README.md) · [Participant sensitivity](output/JNM-candidate-work/analysis/beijing-case-review/README.md) · [Repeated simulation on each scan](output/JNM-candidate-work/analysis/refits/README.md)

## Decoding a movie across two recording sessions

In the Allen Brain Observatory recordings, a frozen decoder estimated movie frame intensity from identified cells in mouse visual cortex. At a common ridge penalty of 1, per-cell rescaling and CORAL reduced mean accuracy relative to the unaligned decoder. At 30, each gained about 0.025 R² over the unaligned decoder at that penalty. When other mice’s validation scores selected each method’s penalty, mean repeat R² across 20 mice was 0.105 without alignment, 0.067 with per-cell rescaling and 0.072 with CORAL. The paired CORAL gain over per-cell rescaling was 0.0058 R² (95% interval −0.0342 to 0.0252). These comparisons apply to held-out presentations of the same movie. [Recording analysis and replay](output/JNM-Allen-candidate/analysis/allen/README.md) · [Within-session reference](output/JNM-Allen-candidate/analysis/allen/results/trial_reference.csv)

## Run the synthetic example

From the repository root with Python 3.10.19, run the following commands. The example generates two scans each for five fictional participants.

```sh
python -m pip install -r requirements-benchmark.txt
python -m benchmark.example demo.npz
python -m benchmark demo.npz demo-results --penalties 0.01 1 10 --state-comparisons
```

Open `demo-results/state_summary.csv` for cohort estimates and paired intervals. In `demo-results/state_pairs.csv`, the four signed contributions add to the difference between source and repeat R² for each participant. [Read the four contributions](benchmark/README.md#read-the-four-contributions-to-recall-loss)

## Use your own repeat scans

If your lab has one labeled connectivity matrix per person per visit, list the CSV files in a scan manifest and convert it with `python -m benchmark.prepare_csv scans.csv connectomes.npz`. Then run `python -m benchmark connectomes.npz my-results --state-comparisons`. The walkthrough shows both file layouts, how to align parcel labels, and which output row gives the baseline-to-follow-up change. [Own-data walkthrough](benchmark/README.md#run-your-own-repeat-scan-data)

## Data and reproduction

The source manifests identify the connectomes, recording sessions and checksums. The replay guide gives the commands for each cohort, the worked Beijing comparison and the within-session recording reference. [Source data](docs/DATA.md) · [Study replay](docs/FINAL_STUDY_REPLAY.md) · [Toolbox replay](docs/REPRODUCIBILITY.md)

## Citation and licenses

Bayazit Karaman, *Readout transfer across repeat structural connectomes and neural recordings*, v0.6.0 (2026). Please cite the original datasets when using them. [Software citation](CITATION.cff) · [Zenodo DOI for all versions](https://doi.org/10.5281/zenodo.24537512) · [Data and software sources](docs/DATA.md)

The author's original code and documentation use the MIT license. Original derived tables and figures use CC BY 4.0. The bundled conn2res code retains its BSD 3-Clause license, and the input datasets retain their providers' terms. [MIT](LICENSE) · [CC BY 4.0](LICENSE-data.txt) · [conn2res license](vendor/LICENSE)
