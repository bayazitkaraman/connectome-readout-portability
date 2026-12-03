# Study protocols

These documents record the questions, scoring rules and, where documented, the results known when each analysis was specified.

## Decoder transfer and calibration

| Study question | Protocol |
| --- | --- |
| How well does a decoder generalize across people in the initial Lausanne experiment? | [Feasibility study](PROTOCOL.md) and [rewired-network controls](CONTROL_PROTOCOL.md) |
| How well does an NKI participant’s decoder transfer to a second visit? | [Repeat-scan comparison](NKI_RETEST_PROTOCOL.md) |
| Does the first scan reduce the number of labeled target examples needed? | [NKI calibration](NKI_CALIBRATION_PROTOCOL.md) and [Beijing replication](REPLICATION_CALIBRATION_PROTOCOL.md) |
| What does a participant’s first scan add to a pool of other people’s scans? | [Pooled decoder augmentation](POOL_AUGMENTATION_PROTOCOL.md) |
| Is the benefit associated with wiring similarity or connection density? | [Wiring similarity](ANATOMY_ADVANTAGE_PROTOCOL.md) and [density controls](DENSITY_CHECK_PROTOCOL.md) |
| Does transfer improve between direction halves of one acquisition? | [NKI split-half comparison](NKI_SPLIT_HALF_PROTOCOL.md) |
| Can the frozen readout recover the product of three past inputs? | [Nonlinear recall in both cohorts](NONLINEAR_RECALL_PROTOCOL.md) |

## Protocols filed with their results

| Analysis | Protocol |
| --- | --- |
| Input maps, graph representations and reservoir settings | [Matched-noise sensitivity across maps and settings](../results/headline-robustness/protocol.md) and [donor selection across pipelines](../results/pipeline-robustness/PROTOCOL.md) |
| Acquisition and reconstruction | [Numerical perturbations](../results/numerical-repeat/PROTOCOL.md) and [Beijing Schaefer-200 repeat scans](../results/schaefer200-repeat/protocol.md) |
| Recovering repeat-scan recall | [Unlabeled alignment](../results/portability-baseline/protocol.md), [labeled calibration budgets](../results/calibration-budget-curve/protocol.md) and [training across first-visit reconstructions](../results/source-augmentation/protocol.md) |
| Sensitivity to a known individual calibration advantage | [Synthetic positive control](../results/density-controls/positive-control/PROTOCOL.md) |

The [fixed-penalty diagnostic](../results/matched-penalty-diagnostic/protocol.md) followed the initial comparison at transfer-selected penalties. The [two-candidate analysis](../results/alignment-penalty-selection/protocol.md) then evaluated method-specific tuning at 1 and 10. The [six-candidate sensitivity analysis](../results/alignment-penalty-grid/protocol.md) widened this grid after the two-candidate results were examined, using the same participants, maps and evaluation streams.

The [paper results index](../results/README.md) links the figures and tables to the corresponding outputs.
