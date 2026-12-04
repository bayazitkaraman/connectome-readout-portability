"""Verify paired mouse identities and describe the selected Allen recording cohort."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import median
from collections import Counter


HERE = Path(__file__).resolve().parent
SNAPSHOT_MD5 = "3f68c123f439b0d48d2b6379f2ff2500"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def parse_date(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def mouse_and_field(session):
    donor = session["specimen"]["donor"]
    drivers = [line["name"] for line in donor["transgenic_lines"]
               if line["transgenic_line_type_name"] == "driver" and "cre" in line["name"].lower()]
    if len(drivers) != 1 or session["specimen"]["donor_id"] != donor["id"]:
        raise ValueError(f"Invalid donor identity or ambiguous Cre line in session {session['id']}")
    return dict(donor_id=donor["id"], external_mouse_id=donor["external_donor_name"],
                container_id=session["experiment_container_id"], sex=donor["sex"], cre_line=drivers[0],
                genotype=donor["full_genotype"], target_area=session["targeted_structure"]["acronym"],
                imaging_depth_um=session["imaging_depth"], date_of_birth=donor["date_of_birth"])


def audit(pairs_path, metadata_path, output):
    raw = metadata_path.read_bytes()
    if hashlib.md5(raw).hexdigest() != SNAPSHOT_MD5:
        raise ValueError("Allen experiment metadata differ from the extraction snapshot")
    experiments = {row["id"]: row for row in json.loads(raw)}
    rows = []
    for p in read_csv(pairs_path):
        source = experiments[int(p["source_session"])]
        repeat = experiments[int(p["repeat_session"])]
        fields = mouse_and_field(source)
        if fields != mouse_and_field(repeat):
            raise ValueError(f"Donor, genetics or imaging field differs within mouse {p['mouse']}")
        if (fields["donor_id"] != int(p["mouse"]) or fields["container_id"] != int(p["container"])
                or fields["target_area"] != "VISp" or source["stimulus_name"] != p["source_type"]
                or repeat["stimulus_name"] != p["repeat_type"]
                or {p["source_type"], p["repeat_type"]} != {"three_session_A", "three_session_B"}):
            raise ValueError(f"Pair manifest conflicts with Allen metadata for mouse {p['mouse']}")
        first, last = (parse_date(s["date_of_acquisition"]) for s in (source, repeat))
        spacing = (last - first).total_seconds() / 86400
        if spacing <= 0 or abs(spacing - float(p["interval_days"])) > 1e-10:
            raise ValueError(f"Acquisition times conflict with pair ordering for mouse {p['mouse']}")
        age_days = (first.date() - parse_date(fields.pop("date_of_birth")).date()).days
        rows.append(dict(**fields, source_age_days=age_days, source_session_id=source["id"],
                         repeat_session_id=repeat["id"], source_protocol=p["source_type"],
                         repeat_protocol=p["repeat_type"], source_date=source["date_of_acquisition"],
                         repeat_date=repeat["date_of_acquisition"], interval_days=spacing,
                         matched_cells=int(p["matched_cells"])))
    rows.sort(key=lambda r: r["container_id"])
    for key in ("donor_id", "container_id", "external_mouse_id"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Repeated {key} in a cohort with one paired acquisition per mouse")
    if not rows:
        raise ValueError("No mice in the pair manifest")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "cohort_metadata.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    counts = {key: dict(sorted(Counter(r[key] for r in rows).items()))
              for key in ("sex", "cre_line", "imaging_depth_um", "source_protocol")}
    numeric = {}
    for key in ("source_age_days", "interval_days", "matched_cells"):
        values = [r[key] for r in rows]
        numeric[key] = dict(min=min(values), median=median(values), max=max(values))
    summary = dict(metadata_md5=SNAPSHOT_MD5, pairs_sha256=hashlib.sha256(pairs_path.read_bytes()).hexdigest(),
                   n_mice=len(rows), counts=counts, ranges=numeric)
    (output / "cohort_metadata_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=HERE / "data-work/pairs.csv")
    parser.add_argument("--metadata", type=Path, default=HERE / "data-work/ophys_experiments.json",
                        help="Pinned Allen metadata file created by fetch_allen.py")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    options = parser.parse_args()
    audit(options.pairs, options.metadata, options.output)
