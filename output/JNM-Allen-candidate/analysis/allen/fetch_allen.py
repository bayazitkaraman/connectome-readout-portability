"""Extract Natural Movie One onset responses from paired public Allen Visual Coding 2P NWBs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re

import h5py
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE = "https://allen-brain-observatory.s3.us-west-2.amazonaws.com/visual-coding-2p/"
DEFAULT = Path(__file__).resolve().parent / "data-work"
PIPE = "processing/brain_observatory_pipeline"
MOVIE = "natural_movie_one"
FRAMES = 900
MIN_CELLS = 10
METADATA_MD5 = "3f68c123f439b0d48d2b6379f2ff2500"


def session_client():
    s = requests.Session()
    retry = Retry(total=5, connect=5, read=5, backoff_factor=.4, status_forcelist=[429, 500, 502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


class RangeFile(io.RawIOBase):
    """Read-only seekable HDF5 byte source. Verify the provider ETag on each read."""
    block = 1024 * 1024

    def __init__(self, url, client):
        self.url, self.client = url, client
        response = client.head(url, timeout=(15, 60))
        response.raise_for_status()
        self.size = int(response.headers["Content-Length"])
        self.etag = response.headers["ETag"]
        self.position = 0
        self.blocks = {}

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence]+offset
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.position
        start, end = self.position, min(self.position+size, self.size)
        self.position = end
        if end <= start:
            return b""
        regions = []
        for index in range(start//self.block, (end-1)//self.block+1):
            first = index*self.block
            last = min(self.size, first+self.block)
            if index not in self.blocks:
                r = self.client.get(self.url, headers={"Range":f"bytes={first}-{last-1}",
                                       "If-Match":self.etag}, timeout=(15, 60))
                r.raise_for_status()
                if r.status_code != 206 or len(r.content) != last-first or r.headers["ETag"] != self.etag:
                    raise ValueError(f"Unexpected ranged response {self.url} {index}")
                self.blocks[index] = r.content
            regions.append(self.blocks[index][max(start-first,0):min(end-first,last-first)])
        return b"".join(regions)

    def readinto(self, out):
        buff = self.read(len(out))
        out[:len(buff)] = buff
        return len(buff)


def session_rows(metadata):
    eligible = {}
    for row in metadata:
        container = row["experiment_container"]
        if row["targeted_structure"]["acronym"] != "VISp" or container["failed"]:
            continue
        kind = row["stimulus_name"]
        if kind not in ("three_session_A", "three_session_B"):
            continue
        donor = row["specimen"]["donor"]
        assert donor["id"] == row["specimen"]["donor_id"]
        compact = dict(container=container["id"], session=row["id"], protocol=kind,
                       date=row["date_of_acquisition"], donor=donor["id"],
                       external_mouse=donor["external_donor_name"], depth=row["imaging_depth"],
                       genotype=donor["full_genotype"])
        by_kind = eligible.setdefault(container["id"], {})
        if kind in by_kind:
            raise ValueError(f"Ambiguous session {container['id']} {kind}")
        by_kind[kind] = compact
    result = []
    for key, kinds in sorted(eligible.items()):
        if len(kinds) == 2:
            a, b = sorted(kinds.values(), key=lambda r:(r["date"],r["session"]))
            assert a["donor"] == b["donor"] and a["date"] < b["date"]
            result.append((a,b))
    return result


def session_data(record, folder):
    ident = record["session"]
    url = BASE+f"ophys_experiment_data/{ident}.nwb"
    client = session_client()
    stream = RangeFile(url, client)
    try:
        local = folder/f"{ident}.nwb"
        if local.exists() and local.stat().st_size == stream.size:
            # Optional locally cached originals must match the Allen multipart ETag.
            parts = []
            with local.open("rb") as local_file:
                for block in iter(lambda:local_file.read(16*1024*1024), b""):
                    parts.append(hashlib.md5(block).digest())
            local_etag = hashlib.md5(b"".join(parts)).hexdigest()+"-"+str(len(parts))
            if local_etag != stream.etag.strip('"'):
                raise ValueError(f"Local NWB multipart hash mismatch: {ident}")
            handle = local
        else:
            handle = stream
        with h5py.File(handle,"r") as f:
            assert int(f["general/session_id"][()]) == ident
            seg = f[PIPE+"/ImageSegmentation"]
            cell_ids = seg["cell_specimen_ids"][:]
            plane = f[PIPE+"/DfOverF/imaging_plane_1"]
            trace = plane["data"]
            names = plane["roi_names"][:].astype(str)
            indices = np.array([int(re.fullmatch(r"roi_(\d+)",name)[1]) for name in names])
            np.testing.assert_array_equal(indices, np.arange(len(cell_ids)))
            assert len(set(cell_ids[cell_ids>0])) == (cell_ids>0).sum()
            assert len(cell_ids) == len(seg["roi_ids"]) == trace.shape[0]
            stim = f["stimulus/presentation/"+MOVIE+"_stimulus"]
            frame = stim["data"][:].ravel()
            duration = stim["frame_duration"][:]
            stamps = stim["timestamps"][:]
            expected = np.arange(FRAMES)
            complete = [on for on in np.flatnonzero(frame==0)
                        if np.array_equal(frame[on:on+FRAMES],expected)]
            nrep = len(complete)
            if nrep < 10:
                raise Ineligible(f"session {ident} contains {nrep} complete ordered presentations")
            starts = duration[:,0]
            assert duration.shape == (len(frame),2) and (duration[:,1]>=starts).all()
            assert starts.min()>=0 and starts.max()<trace.shape[1] and (np.diff(starts)>=0).all()
            trace_clock = plane["timestamps"][:]
            timing_err = float(np.max(np.abs(trace_clock[starts]-stamps)))
            assert timing_err < 1.e-5, (ident,timing_err)
            splits = np.stack([starts[on:on+FRAMES] for on in complete[:10]])
            blocks = []
            for onset in splits[:10]:
                first, last = int(onset[0]), int(onset[-1])
                segment = trace[:,first:last+1]
                blocks.append(segment[:,onset-first].T)
            data = np.stack(blocks)
            # Verify every frame of the canonical movie on this session by SHA-256.
            templ = f["stimulus/templates/"+MOVIE+"_image_stack/data"]
            assert templ.shape[0] == FRAMES and templ.dtype == np.uint8
            digest = hashlib.sha256()
            luma = []
            for start in range(0,FRAMES,templ.chunks[0] if templ.chunks else 60):
                stop = min(FRAMES,start+(templ.chunks[0] if templ.chunks else 60))
                pixels = np.ascontiguousarray(templ[start:stop])
                digest.update(pixels)
                luma.extend(pixels.mean(axis=(1,2)))
            delta = np.diff(splits[:10],axis=1)
            info = dict(**record, nwb_url=url, nwb_etag=stream.etag, nwb_bytes=stream.size,
                        input_cells=trace.shape[0], movie_repeats=nrep, movie_frames=FRAMES,
                        movie_template_shape=list(templ.shape), movie_sha256=digest.hexdigest(),
                        duplicate_onsets=int((delta==0).sum()), skipped_imaging_ticks=int(np.maximum(delta-1,0).sum()),
                        worst_timestamp_discrepancy_sec=timing_err, imaging_frame_interval_sec=float(np.median(np.diff(trace_clock))),
                        accessed_remote_bytes=sum(map(len,stream.blocks.values())))
        return info,cell_ids,data,np.array(luma),splits[:10]
    finally:
        stream.close()
        client.close()


class Ineligible(Exception):
    pass


def pair_data(job):
    (rec1,rec2), folder = job
    person,container = rec1["donor"],rec1["container"]
    base = folder/"pairs"/f"{person}_{container}"
    cachefile = base.with_suffix(".npz")
    infofile = base.with_suffix(".json")
    if cachefile.exists() and infofile.exists():
        info=json.loads(infofile.read_text())
        if info["npz_sha256"] != hashlib.sha256(cachefile.read_bytes()).hexdigest():
            raise ValueError(f"Corrupt cached extract {cachefile}")
        return info
    try:
        a, cells_a, x, ya, starts_a = session_data(rec1,folder)
        b, cells_b, z, yb, starts_b = session_data(rec2,folder)
    except Ineligible as exc:
        return dict(container=container,mouse=person,status="ineligible",reason=str(exc))
    assert a["movie_sha256"] == b["movie_sha256"]
    np.testing.assert_array_equal(ya,yb)
    cells, i, j = np.intersect1d(cells_a,cells_b,return_indices=True)
    valid = (cells>0) & np.isfinite(x[:,:,i]).all(axis=(0,1)) & np.isfinite(z[:,:,j]).all(axis=(0,1))
    cells,i,j = cells[valid],i[valid],j[valid]
    if len(cells)<MIN_CELLS:
        return dict(container=container,mouse=person,status="ineligible",reason=f"{len(cells)} common finite cells")
    np.testing.assert_array_equal(cells_a[i],cells_b[j])
    tmp_cache = base.with_suffix(f".{os.getpid()}.partial")
    with tmp_cache.open("wb") as f:
        np.savez_compressed(f,source=x[:,:,i],repeat=z[:,:,j],luminance=ya,cell_ids=cells,
            source_cell_indices=i,repeat_cell_indices=j,frame_ids=np.arange(FRAMES),
            source_onsets=starts_a,repeat_onsets=starts_b,mouse_id=person,container_id=container,
            source_session_id=rec1["session"],repeat_session_id=rec2["session"],
            source_type=rec1["protocol"],repeat_type=rec2["protocol"],
            source_date=rec1["date"],repeat_date=rec2["date"])
    tmp_cache.replace(cachefile)
    info=dict(mouse=person,container=container,status="included",matched_cells=len(cells),
              source=a,repeat=b,npz_sha256=hashlib.sha256(cachefile.read_bytes()).hexdigest())
    tmp_info = base.with_suffix(f".{os.getpid()}.json.partial")
    tmp_info.write_text(json.dumps(info,indent=2)+"\n")
    tmp_info.replace(infofile)
    return info


def run(folder,n_mice,workers):
    folder.mkdir(exist_ok=True,parents=True)
    (folder/"pairs").mkdir(exist_ok=True)
    metadata=folder/"ophys_experiments.json"
    if not metadata.exists():
        response=session_client().get(BASE+"ophys_experiments.json",timeout=90)
        response.raise_for_status()
        metadata.write_bytes(response.content)
    blob=metadata.read_bytes()
    if hashlib.md5(blob).hexdigest()!=METADATA_MD5:
        raise ValueError("Allen metadata snapshot differs")
    roster=session_rows(json.loads(blob))
    accepted,ledger=set(),[]
    # Bound concurrent remote jobs and commit eligibility decisions in container order.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cursor = 0
        while cursor<len(roster) and len(accepted)<n_mice:
            batch=[]
            batch_mice=set()
            while cursor<len(roster) and len(batch)<min(workers,n_mice-len(accepted)):
                pair=roster[cursor]
                mouse=pair[0]["donor"]
                if mouse in batch_mice:
                    break
                cursor+=1
                if mouse in accepted:
                    ledger.append(dict(container=pair[0]["container"],mouse=mouse,status="duplicate mouse"))
                    continue
                batch.append((pair,folder))
                batch_mice.add(mouse)
            for info in pool.map(pair_data,batch):
                ledger.append(info)
                if info["status"]=="included":
                    accepted.add(info["mouse"])
                print(f"{info['container']} {info['status']} ({len(accepted)}/{n_mice})",flush=True)
                (folder/"selection.json").write_text(json.dumps(ledger,indent=2)+"\n")
    if len(accepted)!=n_mice:
        raise ValueError(f"Only {len(accepted)} eligible mice")
    (folder/"selection.json").write_text(json.dumps(sorted(ledger,key=lambda r:r["container"]),indent=2)+"\n")
    verify(folder, n_mice)
    return ledger


def write_table(path,rows):
    with path.open("w", newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(folder,n_mice):
    ledger=sorted(json.loads((folder/"selection.json").read_text()),key=lambda r:r["container"])
    included=[r for r in ledger if r["status"]=="included"]
    assert len(included)==n_mice and len(set(r["mouse"] for r in included))==n_mice
    hashes={r[role]["movie_sha256"] for r in included for role in ("source","repeat")}
    assert len(hashes)==1
    metas=session_rows(json.loads((folder/"ophys_experiments.json").read_bytes()))
    lookup={pair[0]["container"]:pair for pair in metas}
    assert [r["container"] for r in ledger]==sorted(k for k in lookup if k<=ledger[-1]["container"])
    seen=set()
    sources=[]
    targets=[]
    cells=[]
    intervals=[]
    luma=None
    for row in ledger:
        early,late=lookup[row["container"]]
        assert early["donor"]==row["mouse"]==late["donor"]
        if row["status"]=="duplicate mouse":
            assert row["mouse"] in seen
            continue
        assert row["mouse"] not in seen
        if row["status"]=="ineligible":
            assert row["reason"]
            continue
        assert row["status"]=="included"
        seen.add(row["mouse"])
        age=(np.datetime64(late["date"][:-1])-np.datetime64(early["date"][:-1]))/np.timedelta64(1,"D")
        assert age>0
        intervals.append(float(age))
        d=folder/"pairs"/f"{row['mouse']}_{row['container']}.npz"
        assert sha256_file(d)==row["npz_sha256"]
        with np.load(d) as p:
            assert p["mouse_id"].item()==row["mouse"]
            np.testing.assert_array_equal(p["frame_ids"],np.arange(900))
            assert len(p["cell_ids"])==len(set(p["cell_ids"]))==row["matched_cells"]>=MIN_CELLS
            assert (np.diff(p["cell_ids"])>0).all()
            for name in ("source","repeat"):
                assert p[name].shape==(10,900,row["matched_cells"]) and np.isfinite(p[name]).all()
                assert p[name+"_onsets"].shape==(10,900) and (np.diff(p[name+"_onsets"],axis=1)>=0).all()
                assert len(set(p[name+"_cell_indices"]))==row["matched_cells"]
                assert p[name+"_session_id"].item()==row[name]["session"]
            if luma is None:
                luma=p["luminance"].copy()
            else:
                np.testing.assert_array_equal(luma,p["luminance"])
            cells.append(len(p["cell_ids"]))
        for k in ("source","repeat"):
            sources.append(dict(role=k,**row[k]))
        targets.append(dict(mouse=row["mouse"],container=row["container"],source_session=early["session"],
                            repeat_session=late["session"],source_type=early["protocol"],repeat_type=late["protocol"],
                            interval_days=age,matched_cells=row["matched_cells"],npz_sha256=row["npz_sha256"]))
    write_table(folder/"pairs.csv",targets)
    write_table(folder/"sessions.csv",sources)
    write_table(folder/"eligibility.csv",[dict(container=r["container"],mouse=r["mouse"],
                status=r["status"],reason=r.get("reason","")) for r in ledger])
    info=dict(n_mice=n_mice,source_metadata_md5=METADATA_MD5,approached=len(ledger),
              qualified_metadata_mice=len(set(x[0]["donor"] for x in metas)),
              valid_metadata_containers=len(metas),common_movie_sha256=next(iter(hashes)),
              frame_luminance_sha256=hashlib.sha256(luma.astype("<f8").tobytes()).hexdigest(),
              matched_cells_range=[min(cells),max(cells)],median_matched_cells=float(np.median(cells)),
              interval_days_range=[min(intervals),max(intervals)],median_interval_days=float(np.median(intervals)),
              total_duplicate_onsets=sum(x["duplicate_onsets"] for x in sources),
              total_skipped_imaging_ticks=sum(x["skipped_imaging_ticks"] for x in sources),
              worst_timestamp_discrepancy_sec=max(x["worst_timestamp_discrepancy_sec"] for x in sources),
              original_bytes=sum(x["nwb_bytes"] for x in sources),cached_extraction_bytes=sum(q.stat().st_size for q in (folder/"pairs").glob("*.npz")))
    (folder/"extraction_verification.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info,indent=2),flush=True)


def sha256_file(path):
    digest=hashlib.sha256()
    with path.open("rb") as f:
        for section in iter(lambda:f.read(1024*1024),b""):
            digest.update(section)
    return digest.hexdigest()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    parser.add_argument("--mice",type=int,default=20)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--verify", action="store_true",help="Check completed extracts and write provenance tables without network access.")
    args=parser.parse_args()
    if args.verify:
        verify(args.output,args.mice)
    else:
        run(args.output,args.mice,args.workers)
