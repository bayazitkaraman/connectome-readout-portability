"""Describe identity 0025913 and repeat wide-grid selection after excluding it."""
from pathlib import Path
import argparse
import json
import os
for name in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import pandas as pd

PERSON = "0025913"
OUT = Path(__file__).resolve().parent


def reselect(frame):
    people = sorted(frame.target_id.unique())
    penal = ["parcel", "coral_0.001", "coral_0.01", "coral_0.1"]
    n = len(people)
    alphas = np.sort(frame.alpha.unique())
    maps = sorted(frame.map_key.unique())
    ix = pd.MultiIndex.from_product([people, maps, penal, alphas],
            names=["target_id","map_key","method","alpha"])
    ordered = frame.set_index(ix.names).reindex(ix)
    shape = (n, len(maps),len(penal)*len(alphas))
    val = ordered.validation_mse.to_numpy().reshape(shape)
    target = ordered.fresh_repeat_r2.to_numpy().reshape(shape)
    assert np.isfinite(val).all() and np.isfinite(target).all()
    rows = np.arange(n)[:,None]
    maprows = np.arange(len(maps))[None,:]
    groups = [np.arange(j*len(alphas),(j+1)*len(alphas)) for j in range(len(penal))]
    groups.append(np.concatenate(groups[1:]))

    def evaluate(counts, save_choices=False):
        total = (counts @ val.reshape(n,-1)).reshape(len(counts),len(maps),-1)
        results, selected_indices = [], []
        for indices in groups:
            donors = total[:,:,indices][:,None]-counts[:,:,None,None]*val[:,:,indices]
            selected = indices[np.argmin(donors,axis=-1)]
            score = target[rows,maprows,selected].mean(axis=2)
            results.append(np.sum(counts*score,axis=1)/n)
            if save_choices:
                selected_indices.append(selected[0])
        return np.stack(results,axis=1),selected_indices
    est,selections = evaluate(np.ones((1,n),int),True)
    for i in range(n):
        donor_val=val[np.arange(n)!=i].mean(axis=0)
        for inds,chosen in zip(groups,selections):
            np.testing.assert_array_equal(chosen[i],inds[donor_val[:,inds].argmin(axis=-1)])
    draws=10000
    samples=np.random.default_rng(20261129).integers(n,size=(draws,n))
    counts=np.zeros((draws,n),int)
    np.add.at(counts,(np.arange(draws)[:,None],samples),1)
    boot=np.concatenate([evaluate(counts[j:j+24])[0] for j in range(0,draws,24)])
    out=[]
    for j,name in enumerate(penal+["coral_joint"]):
        lo,hi = np.quantile(boot[:,j]-boot[:,0],[.025,.975])
        out.append(dict(procedure=name,n=n,mean_repeat_r2=est[0,j],gain=est[0,j]-est[0,0],low=lo,high=hi))
    return pd.DataFrame(out)


def main(project):
    other = OUT.parent/"beijing"
    frame = pd.read_csv(other/"candidate_scores.csv.gz",dtype={"target_id":str},float_precision="round_trip")
    choices = pd.read_csv(other/"choices.csv",dtype={"target_id":str})
    delta = pd.read_csv(other/"participant_contrasts.csv",dtype={"target_id":str}).set_index("target_id")
    wiring = pd.read_csv(project/"results/aligned-loss-diagnostic/wiring_people.csv",dtype={"target_id":str}).query("cohort=='bnu1'").set_index("target_id")
    sorted_wire = wiring.edge_r.sort_values()
    sorted_const = wiring.constant_target_parcels.sort_values(ascending=False)
    assert sorted_wire.index[0] == sorted_const.index[0] == PERSON
    subset=choices.query("target_id==@PERSON and map_key in [11,12]")
    subset.to_csv(OUT/"case_scores.csv",index=False)
    v=frame.query("map_key==11 and method=='coral_0.001' and abs(alpha-0.0003)<1e-11").set_index("target_id").validation_mse
    selected=choices.query("map_key==11 and procedure in ['coral_0.001','coral_joint']")
    sel={p:group[group.target_id!=PERSON].groupby(["method","alpha"]).size().to_string()
            for p,group in selected.groupby('procedure')}
    reduced=frame[frame.target_id!=PERSON]
    fixed=frame.query("map_key==11 and method=='coral_0.001'").pivot(
        index="target_id",columns="alpha",values="validation_mse")
    donor_checks=[]
    for target in fixed.index:
        donors=fixed.drop(target)
        donors_wo_case=donors.drop(PERSON,errors="ignore")
        donor_checks.append(dict(target_id=target,full_donor_ridge=donors.mean().idxmin(),
            donor_ridge_without_case=donors_wo_case.mean().idxmin()))
    pd.DataFrame(donor_checks).to_csv(OUT/"map11_donor_checks.csv",index=False)
    z=reselect(reduced)
    z.to_csv(OUT/"sensitivity_reselected.csv",index=False)
    case=dict(id=PERSON,edge_r=float(sorted_wire.iloc[0]),next_edge=float(sorted_wire.iloc[1]),
        cohort_edge_mean=float(sorted_wire.mean()),mean_constant=float(sorted_const.iloc[0]),
        next_constant=float(sorted_const.iloc[1]),median_constant=float(sorted_const.median()),
        gain=delta.loc[PERSON,["coral_0.01","coral_0.1","coral_joint"]].to_dict(),
        map11_validation=float(v.loc[PERSON]),map11_other_median=float(v.drop(PERSON).median()),
        other56_map11_full_cohort=sel,seed=20261129,draws=10000)
    (OUT/"case.json").write_text(json.dumps(case,indent=2)+"\n",encoding="utf8")
    print(json.dumps(case,indent=2));print(z.to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--project",type=Path,default=OUT.parents[3])
    main(p.parse_args().project.resolve())
