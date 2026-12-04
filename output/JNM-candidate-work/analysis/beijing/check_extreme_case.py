"""Recompute the largest negative participant-map contrast with direct predictions."""
from pathlib import Path
import argparse
import os
import sys
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var]="1"
import numpy as np
import pandas as pd


def main(folder,project):
    sys.path.insert(0,str(project/"scripts"))
    from matched_penalty_diagnostic import (
        CALIBRATION_ROLE, CALIBRATION_N, pilot, read_graphs, moment_map,
        covariance_spectrum, regularized_power, r_squared, weights,
    )
    choices=pd.read_csv(folder/"choices.csv",dtype={"target_id":str}).set_index(["target_id","map_key","procedure"])
    recall=choices.fresh_repeat_r2.unstack("procedure")
    person,key=(recall.coral_joint-recall.parcel).idxmin()
    graphs,people,_=read_graphs("bnu1")
    i=list(map(str,people)).index(person)
    train_id=10000+i
    repeat_id=train_id+len(people)
    source,repeat=[pilot.reservoir(visit[i],.9) for visit in graphs]
    mapping=pilot.input_map(graphs.shape[-1],key)
    x,y=pilot.simulate(source,mapping,train_id,0,pilot.FIT_N)
    model=pilot.RidgeFamily.from_design((x,y))
    cal,_=pilot.simulate(repeat,mapping,repeat_id,CALIBRATION_ROLE,CALIBRATION_N)
    ms,mt,scales,sc,tc=moment_map(x,cal)
    active=~(sc|tc)
    xx,yy=pilot.combine([pilot.simulate(repeat,mapping,repeat_id,937,pilot.TEST_N,k)
                          for k in range(pilot.TEST_STREAMS)])
    rows=[]
    for name in ("parcel","coral_0.001","coral_0.01","coral_0.1","coral_joint"):
        stored=choices.loc[person,key,name]
        if stored.method=="parcel":
            aligned=ms+(xx-mt)*scales
        else:
            gamma=float(stored.method.split("_")[1])
            ts=covariance_spectrum((cal-mt)[:,active])
            ss=covariance_spectrum((x-ms)[:,active])
            transform=regularized_power(ts,gamma,-.5) @ regularized_power(ss,gamma,.5)
            aligned=np.broadcast_to(ms,xx.shape).copy()
            aligned[:,active]+=(xx-mt)[:,active]@transform
        actual=r_squared(yy,(aligned-model.mx)@weights(model,stored.alpha)+model.my)
        assert abs(actual-stored.fresh_repeat_r2)<1.e-10
        rows.append(dict(target_id=person,map_key=key,procedure=name,alpha=stored.alpha,
                         direct_r2=actual,archived_in_candidate=stored.fresh_repeat_r2))
    pd.DataFrame(rows).to_csv(folder/"direct_case_check.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    folder=Path(__file__).resolve().parent
    p.add_argument("--output",type=Path,default=folder)
    p.add_argument("--project",type=Path,default=folder.parents[3])
    args=p.parse_args()
    main(args.output,args.project.resolve())
