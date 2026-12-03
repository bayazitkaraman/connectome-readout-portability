"""Export Tables S14 and S15 of the matched-penalty diagnostic."""
import csv
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1] / "results"
    summary = root / "matched-penalty-diagnostic" / "summary.csv"
    destination = root / "jnm-diagnostic-tables"
    destination.mkdir(exist_ok=True)
    with summary.open(encoding="utf-8", newline="") as input_file:
        reader = csv.DictReader(input_file)
        rows = list(reader)
        fields = reader.fieldnames
    if not rows or fields is None:
        raise ValueError(f"No cohort summaries in {summary}")
    membership = {
        "S14": {"unaligned", "parcel", "coral"},
        "S15": {"coral_minus_parcel", "unaligned_minus_parcel", "unaligned_minus_coral"},
    }
    observed = {row["comparison"] for row in rows}
    if observed != membership["S14"] | membership["S15"]:
        raise ValueError(f"Unexpected comparisons in {summary}: {sorted(observed)}")
    for table, comparisons in membership.items():
        with (destination / f"{table}.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(row for row in rows if row["comparison"] in comparisons)


if __name__ == "__main__":
    main()
