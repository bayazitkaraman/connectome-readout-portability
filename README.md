# Measuring decoder transfer across repeat structural connectomes

This benchmark measures how much recall a linear decoder loses when the structural connectome used in a simulation is replaced by a repeat measurement. Both networks receive the same input and the decoder keeps its fitted weights. Four contributions account for the change in held-out R² for each scan pair. They quantify overall disturbance power, differences in power across regions, cross-region second moments and the interaction with the decoder's source prediction errors. The first term uses size-matched isotropic noise as the reference.

The reservoir dynamics come from conn2res. This benchmark adds the repeat-scan experiment, including participant-held-out penalty selection, a matched-noise control and paired estimates of the loss in recall. [conn2res paper](https://doi.org/10.1038/s41467-024-44900-4) · [Bundled simulator and upstream version](vendor/README.md)

**[Download release v0.4.0](https://github.com/bayazitkaraman/connectome-readout-portability/releases/tag/v0.4.0)** for the toolbox, synthetic example and participant-level results from all 820 participant–map comparisons.

[Run the synthetic example](#run-the-synthetic-example) · [Use your own repeat scans](benchmark/README.md#run-your-own-repeat-scan-data) · [Paper figures and tables](results/README.md) · [Reproduce the study](docs/REPRODUCIBILITY.md)

## What the repeat scans showed

The study used 25 participants from the Nathan Kline Institute–Rockland Sample (NKI) and 57 from Beijing Normal University (Beijing). On each of ten input maps, isotropic noise matched to the size of the measured state change overestimated mean repeat-scan recall in both cohorts.

| Cohort | First-scan R² | Expected R² under matched noise | Measured repeat R² | Mean overestimate (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| NKI | 0.192 | 0.185 | 0.082 | 0.103 (0.084 to 0.122) |
| Beijing | 0.201 | 0.192 | 0.127 | 0.065 (0.054 to 0.078) |

Recall is the mean held-out R² across ten input delays. For each participant and map, the ridge penalty was chosen using other participants. The table averages the ten maps within each participant. Intervals resample participants and retain the pairing between the two test conditions. [Participant scores](results/headline-robustness/people.csv) · [Map and cohort estimates](results/headline-robustness/map_portability.csv) · [Figure 1 as a PDF](results/portability-path/Figure_1.pdf)

![Figure 1. Isotropic noise overestimates mean repeat-scan recall on all ten maps in both cohorts. The other panels show state displacement and compare expected and measured recall on the original map at two ridge penalties.](results/portability-path/Figure_1.png)

### Individual recall and unlabeled alignment

| Outcome across ten input maps | NKI (25 people) | Beijing (57 people) |
| --- | --- | --- |
| Mean absolute error in expected repeat R², isotropic → regionally matched noise | 0.1042 → 0.0815 | 0.0669 → 0.0465 |
| Paired reduction in absolute error (95% interval) | 0.0228 (0.0175 to 0.0287) | 0.0204 (0.0155 to 0.0260) |
| Participants whose mean absolute error decreased | 25/25 | 55/57 |
| Mean repeat R², frozen readout before → after unlabeled parcel alignment | 0.0821 → 0.0968 | 0.1266 → 0.1691 |
| Paired gain in recall (95% interval) | 0.0147 (0.0090 to 0.0205) | 0.0425 (0.0339 to 0.0524) |
| Participants whose mean recall improved | 21/25 | 57/57 |

For the error comparison, we took the absolute difference between expected and measured repeat R² for each person and map, then averaged over maps within each person. Both noise controls used the state change measured on the repeat. [Participant and map results](results/jnm-errors/README.md) · [Figure 2](results/jnm-figures/noise_decomposition.pdf)

The mean repeat score of the other participants, evaluated on the same map at the held-out person's ridge penalty, gave mean absolute errors of 0.0545 in NKI and 0.0532 in Beijing. The full spatial control gave errors of 0.0615 and 0.0289, with mean within-map Spearman correlations of 0.75 and 0.73. The paired difference in absolute error between the cohort mean and the full spatial control was −0.0070 R² in NKI (95% interval −0.0183 to 0.0067) and 0.0243 in Beijing (0.0131 to 0.0385). The noise controls use the measured state change for the evaluated pair. [Individual estimates and intervals](results/individual-score-comparators/README.md)

For alignment, 2,352 unlabeled repeat states supplied calibration data. Matching parcel means and standard deviations increased mean recall on nine of ten NKI maps and all ten Beijing maps. At 1% covariance shrinkage, the target-to-source CORAL comparison reached mean repeat R² of 0.0813 in NKI and 0.1592 in Beijing, compared with 0.0968 and 0.1691 after parcel alignment. Parcel alignment exceeded CORAL by 0.0155 R² in NKI (95% paired interval 0.0101 to 0.0209) and 0.0099 in Beijing (0.0073 to 0.0125). Both methods used the same calibration states and the same frozen readout on separate held-out inputs. [Parcel alignment](results/alignment-ten-maps/README.md) · [Covariance alignment](results/coral-ten-maps/README.md) · [Figure 4](results/jnm-figures/coral_alignment.pdf)

### Sensitivity checks

- **Regional noise.** Matching the noise level in each region separately reduced the ten-map mean overestimate to 0.078 R² in NKI and 0.032 in Beijing. On one Beijing map this control underestimated repeat-scan recall. [Results](results/regional-noise/README.md) · [Analysis script](scripts/regional_noise.py)
- **Beijing parcellation.** On one Schaefer-200 input map in the same 57 Beijing participants, isotropic noise overestimated mean repeat-scan R² by 0.072 (95% interval 0.046 to 0.102). [Results](results/schaefer200-repeat/README.md) · [Analysis script](scripts/schaefer200_repeat.py)
- **NKI visit labels.** Excluding the participant whose second-visit code could not be matched left 24 participants. The ten-map isotropic overestimate was 0.106 R² (95% interval 0.086 to 0.124), compared with 0.103 for all 25. [Results](results/nki-visit-sensitivity/README.md) · [Analysis script](scripts/nki_visit_sensitivity.py)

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
- The reproduction guide gives the full replay commands for downloaded or locally stored inputs. [Reproduction guide](docs/REPRODUCIBILITY.md)
- The protocols document the designs and analysis choices for individual comparisons. [Study protocols](protocols/README.md)

## Citation and licenses

Bayazit Karaman, *Readout transfer across repeat structural connectomes*, version 0.4.0. Please also cite the datasets you use. [Software release v0.4.0](https://github.com/bayazitkaraman/connectome-readout-portability/releases/tag/v0.4.0) · [Software citation](CITATION.cff) · [Data and software sources](benchmark/SOURCES.md)

Original code and documentation are licensed under MIT. Original derived tables and figures are licensed under CC BY 4.0. The bundled conn2res code retains its BSD 3-Clause license. [MIT](LICENSE) · [CC BY 4.0](LICENSE-data.txt) · [conn2res license](vendor/LICENSE)
