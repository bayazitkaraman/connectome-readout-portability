# Measuring decoder transfer across repeat structural connectomes

This toolbox measures how much recall a trained decoder retains when the same simulated input is applied to a second structural connectome. The decoder keeps its first-scan weights. Four signed terms divide its change in recall into contributions from the overall state displacement, differences in displacement magnitude across regions, joint changes across regions and alignment of the prediction change with the first-scan errors. The reservoir simulation uses [conn2res](vendor/README.md).

[Download v0.5.1](https://github.com/bayazitkaraman/connectome-readout-portability/releases/tag/v0.5.1) · [Use your own repeat scans](benchmark/README.md#run-your-own-repeat-scan-data) · [Find the figures and Tables S1–S19](results/README.md) · [Reproduce the analyses](docs/STUDY_REPLAY.txt)

## What changed when the repeat states were aligned?

The study tested ten input maps in 25 NKI–Rockland participants and 57 Beijing participants. The NKI deterministic and probabilistic reconstructions came from the same paired acquisitions. At a common ridge penalty of 1, covariance alignment (CORAL) gave higher mean repeat recall than parcel rescaling in all three datasets. At 10, parcel rescaling gave higher mean recall in all three. CORAL used 1% covariance shrinkage throughout this comparison. [Common-penalty results](results/matched-penalty-diagnostic/README.md) · [Four contributions before and after alignment](results/aligned-loss-diagnostic/README.md)

When each method could choose its own penalty, validation on other participants selected among 0.1, 0.3, 1, 3, 10 and 30. The table gives mean held-out repeat recall across the ten maps.

| Dataset | Parcel rescaling R² | CORAL R² | CORAL minus parcel R² (paired 95% interval) |
| --- | ---: | ---: | ---: |
| NKI, deterministic | 0.0944 | 0.1075 | 0.0130 (−0.0060 to 0.0346) |
| NKI, probabilistic | 0.1253 | 0.1360 | 0.0107 (−0.0136 to 0.0417) |
| Beijing | 0.1974 | 0.2489 | 0.0515 (0.0465 to 0.0630) |

In Beijing, validation selected 0.1 for CORAL on all 570 participant–map pairs. At the selected penalties CORAL retained more covariance with the delayed input, with nearly the same mean prediction variance as parcel rescaling. The two NKI intervals included zero. These comparisons apply to the tested penalties and shrinkage. [Six-penalty results](results/alignment-penalty-grid/README.md) · [Table S19](results/jnm-diagnostic-tables/S19.csv) · [Prediction moments](results/prediction-moments/README.md)

The release also includes the planted disturbances with known loss components, the paired NKI tractography comparison, and the comparison of individual repeat scores against noise controls and a cohort-mean estimate. [Planted disturbances](results/planted-loss-diagnostic/README.md) · [NKI reconstructions](results/nki-paired-pipelines/README.md) · [Individual errors and ranks](results/individual-score-comparators/README.md)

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

- The results index links each paper figure and table to its underlying files. [Study results](results/README.md)
- The data guide identifies the NKI and Beijing matrices and the checksums used to verify them. [Source data](docs/DATA.md)
- The reproduction guide gives the full replay commands for downloaded or locally stored inputs. [Current paper replay](docs/STUDY_REPLAY.txt) · [Underlying toolbox replay](docs/REPRODUCIBILITY.md)
- The protocols document the designs and analysis choices for individual comparisons. [Study protocols](protocols/README.md)

## Citation and licenses

Bayazit Karaman, *Readout transfer across repeat structural connectomes*, v0.5.1 (2026). Please cite the original datasets when using them. [Software citation](CITATION.cff) · [Zenodo DOI for all versions](https://doi.org/10.5281/zenodo.24537512) · [Data and software sources](benchmark/SOURCES.md)

The author's original code and documentation use the MIT license. Original derived tables and figures use CC BY 4.0. The bundled conn2res code retains its BSD 3-Clause license, and the input datasets retain their providers' terms. [MIT](LICENSE) · [CC BY 4.0](LICENSE-data.txt) · [conn2res license](vendor/LICENSE)
