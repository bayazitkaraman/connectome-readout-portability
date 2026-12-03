"""Export Table S19 for the six-penalty alignment comparison."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/alignment-penalty-grid"
TARGET = ROOT / "results/jnm-diagnostic-tables/S19.csv"

def main():
    rows=[]
    for name,field in (("performance","method"),("contrasts","comparison"),("selected_moments","metric")):
        with (SOURCE/(name+".csv")).open(newline="") as handle:
            for record in csv.DictReader(handle):
                rows.append(dict(dataset=record["dataset"],quantity=name,metric=record[field],
                                 mean=record["mean"],lower=record["lower"],upper=record["upper"]))
    TARGET.parent.mkdir(parents=True,exist_ok=True)
    with TARGET.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=["dataset","quantity","metric","mean","lower","upper"])
        writer.writeheader()
        writer.writerows(rows)

if __name__=="__main__":
    main()
