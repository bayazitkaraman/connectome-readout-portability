"""Fetch the first two HNU1 DKT visits and verify the provider hashes."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import re
from urllib.request import urlopen
from xml.etree import ElementTree

OUT = Path(__file__).resolve().parent
BASE = "https://open-neurodata.s3.amazonaws.com/"
PREFIX = "m2g/Diffusion/HNU1-8-27-20-m2g-native-csa-det/Connectomes/DKT_space-MNI152NLin6_res-2x2x2/"


def fetch(row):
    dest = OUT / "raw" / row["filename"]
    if dest.exists():
        payload = dest.read_bytes()
    else:
        with urlopen(row["url"], timeout=45) as remote:
            payload = remote.read()
    if len(payload) != row["bytes"] or hashlib.md5(payload).hexdigest() != row["md5"]:
        raise ValueError(row["url"])
    dest.write_bytes(payload)
    return dict(row, sha256=hashlib.sha256(payload).hexdigest())


def main():
    (OUT / "raw").mkdir(exist_ok=True)
    with urlopen(BASE + "?list-type=2&prefix=" + PREFIX, timeout=45) as remote:
        listing = ElementTree.fromstring(remote.read())
    assert listing.findtext("{*}IsTruncated") == "false"
    rows = []
    for obj in listing.findall("{*}Contents"):
        key = obj.findtext("{*}Key")
        match = re.fullmatch(re.escape(PREFIX) + r"sub-(\d+)_ses-([12])_connectome\.csv", key)
        if match:
            rows.append(dict(person=match[1], visit=match[2], filename=Path(key).name, url=BASE+key,
                             bytes=int(obj.findtext("{*}Size")), md5=obj.findtext("{*}ETag").strip('"')))
    people = sorted({row["person"] for row in rows})
    assert len(people) == 30 and len(rows) == 60
    assert {(r["person"], r["visit"]) for r in rows} == {(p, v) for p in people for v in ("1", "2")}
    with ThreadPoolExecutor(max_workers=6) as pool:
        manifest = list(pool.map(fetch, rows))
    assert len({r["sha256"] for r in manifest}) == len(manifest)
    with (OUT/"manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, manifest[0].keys())
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Verified {len(manifest)} graphs in {len(people)} pairs.")


if __name__ == "__main__":
    main()
