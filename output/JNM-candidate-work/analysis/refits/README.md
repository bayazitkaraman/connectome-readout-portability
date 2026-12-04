# Repeated refitting on independent input streams

Refitting the same measured graph on two fresh sets of simulated inputs gave an ICC above 0.995 at each visit in both cohorts. Changing the measured graph while keeping the inputs identical across visits gave ICCs of 0.395 and 0.412 for the two stream sets in NKI and 0.306 and 0.333 in Beijing. Fresh simulation inputs therefore contributed little to the modest between-visit agreement under the tested conditions.

| Comparison | NKI, 25 participants | Beijing, 57 participants |
|---|---:|---:|
| Archived visit 1 vs visit 2, independent inputs | 0.430 (−0.185 to 0.751) | 0.318 (0.059 to 0.529) |
| Visit 1 graph held fixed, fresh inputs A vs B | 0.999 (0.994 to 1.000) | 0.996 (0.993 to 0.998) |
| Visit 2 graph held fixed, fresh inputs A vs B | 0.997 (0.993 to 0.999) | 0.995 (0.992 to 0.997) |
| Visit 1 vs visit 2 on matched inputs A | 0.395 (−0.223 to 0.726) | 0.306 (0.055 to 0.513) |
| Visit 1 vs visit 2 on matched inputs B | 0.412 (−0.205 to 0.735) | 0.333 (0.072 to 0.539) |
| Visit 1 vs visit 2 after averaging A and B within each visit | 0.404 (−0.215 to 0.731) | 0.319 (0.065 to 0.526) |

Values are ICC(A,1) with paired participant-bootstrap 95% percentile intervals. For the last row, each visit contributes one score per participant, averaged over the two stream sets.

## Design

The analysis used linear recall on reference input map 10 for the native NKI deterministic odd-direction graphs and Beijing full-scan graphs. Each participant supplied two visits. The published source-local fitting rule independently selected the ridge penalty on each scan. Training used 2,352 scored steps, validation used 1,176 and testing used four streams of 512 scored steps; each stream had a separate 200-step warm-up. Inputs, targets, graph normalization and the 19-candidate penalty grid followed the original analysis. All 492 fits selected the lightest candidate, 10⁻¹⁴.

In addition to replaying the published visit-specific input streams, each graph was refitted and tested twice, with independent input families A and B. For a given participant and family, the two visits received identical training, validation and test inputs. The roles used separate signals. Other participants received their own streams. Stream keys, parameters, software versions and input checksums are recorded in the output. All 164 archived linear recall scores and corresponding penalty choices reproduced exactly in the reference environment.

Within-visit comparisons hold the graph fixed and vary the training, validation and test inputs together. Matched-input comparisons hold those signals fixed and change the visit graph. The two crossed-input visit comparisons and the comparison after averaging the two simulations per visit are also reported. All intervals use the original ICC(A,1) definition and 10,000 participant resamples, retaining each participant's full set of observations. The ICC estimates for the two NKI stream families are imprecise. These results are conditional on the two new stream families and the original input map; visit differences can reflect multiple acquisition, measurement, or biological factors.

## Score-scale estimates

The root mean square difference in fitted R² between the two stream sets was 0.0010 and 0.0017 on the two fixed NKI visits, and 0.0031 and 0.0036 on the two Beijing visits. When moving between visits with the same stream set, the root mean square differences were approximately 0.025 for NKI and 0.041 for Beijing. These describe differences in score units, independently of the small spread of scores that enters the ICC denominator.

`squared_changes.csv` reports the mean squared difference across visits with matched and independent signals. Within each fixed graph the stream-variance estimate is half the squared difference between independent replicates. The product of the two signed between-visit differences estimates the square of the stream-averaged visit effect under independent A and B draws, with the mean taken across participants. The table reports this signed estimator directly. Subtracting two ICCs does not yield a variance component.

## Reproduction

In the study Python environment, run the following from the project root.

```sh
python output/JNM-candidate-work/analysis/refits/run_refits.py --project-root .
```

The program writes `fitted_scores.csv` (492 scan-level fits), `agreement.csv` (all 16 comparisons), `squared_changes.csv` (10 score-scale estimates) and `settings.json` beside the script. An explicit `--output` path writes the outputs elsewhere. It uses the analyses and original data under the supplied project root.
