"""Summarize edge density and fixed-penalty prediction moments for HNU1."""
import csv
import gzip
import statistics
from pathlib import Path

out=Path(__file__).resolve().parent
with (out/"manifest.csv").open(encoding="utf8") as f:
    rows=list(csv.DictReader(f))
with (out/"edge_counts.csv").open("w",newline="",encoding="utf8") as f:
    w=csv.writer(f);w.writerow(["visit","n","mean","min","max","density"])
    for visit in ("1","2"):
        counts=[len((out/"raw"/r["filename"]).read_bytes().splitlines()) for r in rows if r["visit"]==visit]
        assert len(counts)==30
        w.writerow([visit,len(counts),statistics.mean(counts),min(counts),max(counts),statistics.mean(counts)/3403])
with gzip.open(out/"fixed_participant_scores.csv.gz","rt") as f:
    rows=list(csv.DictReader(f))
with (out/"fixed_moment_differences.csv").open("w",newline="",encoding="utf8") as f:
    w=csv.writer(f);w.writerow(["ridge","coral_minus_parcel_variance","coral_minus_parcel_input_covariance"])
    for a in sorted({float(r["alpha"]) for r in rows}):
        cell={m:[r for r in rows if float(r["alpha"])==a and r["method"]==m] for m in ["coral","parcel"]}
        assert all(len(v)==300 for v in cell.values())
        delta=[statistics.mean(float(r[c]) for r in cell["coral"])-statistics.mean(float(r[c]) for r in cell["parcel"]) for c in ["prediction_variance","input_covariance"]]
        w.writerow([a,*delta])
