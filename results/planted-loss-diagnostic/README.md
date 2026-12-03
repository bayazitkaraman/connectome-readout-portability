# Planted disturbances with known diagnostic contributions

This finite example isolates the four signed contributions to the loss of a frozen readout. Two regional states are scored against a unit-variance label using the fixed weights (2, 1) and zero intercept. Sixteen rows enumerate all combinations of four equally weighted signs, one each for the label, source residual and two noise coordinates. The source prediction equals the label plus a residual of ±√0.002. The constructed states and weights specify the diagnostic inputs directly.

Each disturbance has RMS 0.1 across regions and rows. Independent isotropic noise uses region powers (0.010, 0.010). Unequal independent disturbances keep the same total power but move it to (0.018, 0.002). Using the same sign for both coordinates gives a cross-region second moment of 0.006 while preserving the regional powers. Finally the shared sign is taken from the source residual and then reversed. These last two conditions preserve all spatial second moments.

| Disturbance | Overall | Regional increment | Joint increment | Source-error term | Total loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent isotropic | 0.050 | 0 | 0 | 0 | 0.050 |
| Unequal region powers | 0.050 | 0.024 | 0 | 0 | 0.074 |
| Correlated regions | 0.050 | 0.024 | 0.024 | 0 | 0.098 |
| Correlated and aligned with the source error | 0.050 | 0.024 | 0.024 | 0.028 | 0.126 |
| Same displacement with its sign reversed | 0.050 | 0.024 | 0.024 | −0.028 | 0.070 |

The table gives the exact finite-design expectations in loss of R². Across all 25 comparisons between these values and the toolbox results, the largest absolute difference was below 6 × 10⁻¹⁷ R² in the study environment. The columns in [validation.csv](validation.csv) report the expected contributions alongside those returned by the toolbox.

From the supplementary code root, run `python scripts/planted_loss_diagnostic.py`. To write a separate copy of the table, specify `--output PATH`. This example requires the benchmark dependencies and no participant data.
