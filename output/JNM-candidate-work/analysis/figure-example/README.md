# Recall across six penalties and a worked diagnostic

## Figure caption

Mean repeat-scan recall at six fixed ridge penalties and after separate tuning of each method. The curves show held-out repeat R² averaged over ten input maps within each participant and then across participants. Within each panel, the upper plot enlarges the range around zero and the lower plot shows the full range of the same means. Points labeled “Tuned” show recall when the other participants’ validation streams determined the penalty separately for each target, method and map. The vertical bars are 95% participant-bootstrap intervals with penalty selection repeated in each draw. CORAL used 1% covariance shrinkage. The two NKI reconstructions used the same 25 participants. The four-panel candidate figure also shows all 30 independently evaluated Hangzhou participants.

## Reading the curves

Across the six tested settings, the highest fixed-penalty mean for unaligned recall occurred at 10 in both NKI reconstructions and at 3 in Beijing (R² 0.1207 at 3 and 0.1184 at 10). Parcel rescaling reached its highest mean at 10 in deterministic NKI, 3 in probabilistic NKI and 1 in Beijing. The corresponding CORAL means were highest at 0.3 in both NKI reconstructions and at 0.1 in Beijing. In probabilistic NKI, CORAL was effectively level between 0.1 and 0.3 (0.1411 and 0.1414). The maxima describe the fixed-penalty test curves. The separate points on the right of each panel evaluate penalties selected on other participants’ validation data.

## Worked example for the main text

The middle participant in the sorted list of 57 Beijing identifiers (0025892) illustrates how two alignments can yield the same recall to three decimal places. On the reference map at the lower common penalty (α = 1), source recall was 0.2717. Repeat recall rose from 0.1994 without alignment to 0.2427 with parcel rescaling and 0.2426 with CORAL. CORAL reduced the joint regional contribution by a further 0.0094 R² relative to parcel rescaling, but its source-error contribution was 0.0109 R² larger. Both alignments recovered about 0.043 R². For this pair, matching the cross-regional covariance offered no appreciable additional recall at this penalty. The calculation uses the known evaluation labels to interpret the scored comparison. Selecting an alignment for a new participant requires validation on other participants.

| Repeat states | Overall | Regional | Joint | Source error | Total loss | Repeat R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unaligned | 0.00733 | 0.00744 | 0.03411 | 0.02344 | 0.07231 | 0.19940 |
| Parcel rescaling | 0.00422 | 0.01072 | 0.00456 | 0.00957 | 0.02906 | 0.24265 |
| CORAL | 0.00204 | 0.01139 | −0.00481 | 0.02050 | 0.02912 | 0.24260 |

## Reproduction

Run the following command with NumPy, pandas and Matplotlib installed. The source argument can point to the v0.5.1 submission ZIP, its supplementary code ZIP, or the unpacked project root containing the `results` directory.

```sh
python make_figure_and_example.py --source JNM-v0.5.1-submission.zip --output .
```

The script checks that the 19,260 held-out rows cover 10 maps per participant at every method and penalty; the 54 fixed means match the archived summaries; the independently tuned means match the scores from the explicit selected cells; and all four loss terms sum to source minus repeat recall for every row of the example. The fixed-penalty CSV includes pointwise 95% intervals from 10,000 participant draws at each fixed penalty. The separate tuned CSV carries the archived nested-selection intervals. The fixed curves and outcome-independent worked example require no new fits. The PDF contains vector artwork. The PNG is a 330 dpi preview.

To regenerate the four-panel candidate figure, append the option --hangzhou ../hangzhou when running from this directory, supplying the directory of Hangzhou cohort results. The script additionally checks 5,400 external scores and all 18 fixed and three tuned external means. The four-panel PDF and its machine-readable values have the suffix _external.
