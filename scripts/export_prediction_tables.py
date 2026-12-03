"""Export supplementary Tables S16--S18 and rank correlations for repeated comparisons."""
import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results"
DEST = ROOT / "jnm-diagnostic-tables"


def read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write(name, rows, columns):
    with (DEST / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in columns} for row in rows)


def main():
    DEST.mkdir(exist_ok=True)
    tuning = ROOT / "alignment-penalty-selection"
    performance = read(tuning / "performance.csv")
    contrasts = read(tuning / "contrasts.csv")
    rows = [dict(row, quantity="repeat_r2") for row in performance]
    rows.extend(dict(row, quantity="coral_minus_parcel_repeat_r2") for row in contrasts)
    write("S16.csv", rows, ["dataset", "rule", "quantity", "method", "n_people",
                            "mean", "lower", "upper", "conditional_lower", "conditional_upper"])

    summary = read(ROOT / "prediction-moments/summary.csv")
    common = {"lost_input_covariance", "source_r2", "repeat_r2"}
    splits = {
        "S17": common | {"source_prediction_coupling", "mean_error_coupling", "source_error_term"},
        "S18": common | {"prediction_variance_change", "squared_bias_change", "total_loss"},
    }
    for name, desired in splits.items():
        rows = [row for row in summary if row["metric"] in desired]
        assert {row["metric"] for row in rows} == desired
        if name == "S18":
            selected = read(ROOT / "prediction-moments/selected_contrast_summary.csv")
            for case in selected:
                for metric in ("lost_input_covariance", "prediction_variance_change",
                               "squared_bias_change", "total_loss"):
                    rows.append(dict(dataset=case["dataset"], alpha="method_specific",
                                     comparison="coral_minus_parcel_mapwise_selection",
                                     metric=metric, n_people=case["n_people"], mean=case[metric]))
        write(name + ".csv", rows, ["dataset", "alpha", "comparison", "metric",
                                    "n_people", "mean", "lower", "upper"])

    people = pd.read_csv(ROOT / "matched-penalty-diagnostic/participant_mean.csv",
                         dtype={"target_id": str})
    groups = people.pivot(index="target_id", columns=["dataset", "alpha", "method"], values="cross")
    gains = groups.xs("coral", axis=1, level="method") - groups.xs("parcel", axis=1, level="method")
    det, prob = "nki_deterministic", "nki_probabilistic"
    pairs = [((g, 1), (g, 10)) for g in (det, prob, "beijing")]
    pairs.extend(((det, a), (prob, a)) for a in (1, 10))
    rows = []
    for left, right in pairs:
        paired = gains.loc[:, [left, right]].dropna()
        rho = paired.iloc[:, 0].corr(paired.iloc[:, 1], method="spearman")
        rows.append(dict(dataset_a=left[0], alpha_a=left[1], dataset_b=right[0],
                         alpha_b=right[1], n_people=len(paired), spearman=rho))
    write("paired_rank_dependence.csv", rows,
          ["dataset_a","alpha_a","dataset_b","alpha_b","n_people","spearman"])


if __name__ == "__main__":
    main()
