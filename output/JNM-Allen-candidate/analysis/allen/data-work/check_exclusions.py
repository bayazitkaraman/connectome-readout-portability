"""Count complete movie presentations in containers rejected at the trial-coverage screen."""
from pathlib import Path
import json, sys
import h5py,numpy as np
FOLDER=Path(__file__).resolve().parent
sys.path.insert(0,str(FOLDER.parent))
from fetch_allen import BASE, RangeFile, session_client, session_rows


def main():
    pairs={a["container"]:(a,b) for a,b in session_rows(json.loads((FOLDER/"ophys_experiments.json").read_bytes()))}
    ledger=json.loads((FOLDER/"selection.json").read_text())
    results=[]
    for r in ledger:
        if r["status"]!="ineligible" or "repeats" not in r["reason"]:
            continue
        complete=[]
        for s in pairs[r["container"]]:
            ident=s["session"]
            with session_client() as c, RangeFile(BASE+f"ophys_experiment_data/{ident}.nwb",c) as fobj, h5py.File(fobj,"r") as f:
                frames=f["stimulus/presentation/natural_movie_one_stimulus/data"][:].ravel()
                starts=np.flatnonzero(frames==0)
                valid=sum(np.array_equal(frames[i:i+900],np.arange(900)) for i in starts)
                results.append(dict(container=r["container"],session=ident,frame_rows=len(frames),zero_frames=len(starts),complete_presentations=valid))
                complete.append(valid)
        assert min(complete)<10
    (FOLDER/"excluded_trial_coverage.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)


if __name__=="__main__":
    main()
