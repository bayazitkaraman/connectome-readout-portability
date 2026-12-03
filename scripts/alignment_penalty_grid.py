"""Evaluate method-specific decoder shrinkage using independent repeat validation."""
import argparse
import json
from pathlib import Path

from matched_penalty_diagnostic import (
    CALIBRATION_N, CALIBRATION_ROLE, DRAWS, GAMMA, MAP_KEYS, METHODS, ROOT, SEED,
    covariance_spectrum, fresh_test, matched_matrices, moment_map, pilot, read_graphs,
    regularized_power, weights,
)
import numpy as np
import pandas as pd

GRID = np.array([.1, .3, 1., 3., 10., 30.])
KEY = ["dataset", "target_id", "map_key", "method", "alpha"]
OUTCOMES = ["repeat_r2", "input_covariance", "prediction_variance", "squared_bias"]
MOMENTS = ["lost_input_covariance", "prediction_variance_change", "squared_bias_change", "total_loss"]


def case_scores(source, target, mapping, source_stream, repeat_stream):
    x, y = pilot.simulate(source, mapping, source_stream, 0, pilot.FIT_N)
    ridge = pilot.RidgeFamily.from_design((x, y))
    cal, _ = pilot.simulate(target, mapping, repeat_stream, CALIBRATION_ROLE, CALIBRATION_N)
    ms, mt, scale, const_s, const_t = moment_map(x, cal)
    active = ~(const_s | const_t)
    xval, yval = pilot.simulate(target, mapping, repeat_stream, 1, pilot.VALID_N)
    xtest, ytest = fresh_test(target, mapping, repeat_stream)
    ytest = ytest[:, :len(pilot.DELAYS)]
    my = ytest.mean(axis=0)
    centered_y = ytest - my
    vy = np.mean(centered_y**2, axis=0)
    both = np.vstack([xval, xtest])
    centered = both - mt
    parcel = ms + centered * scale
    coral = np.broadcast_to(ms, both.shape).copy()
    if active.any():
        cov_s = covariance_spectrum((x-ms)[:, active])
        cov_t = covariance_spectrum((cal-mt)[:, active])
        transform = regularized_power(cov_t, GAMMA, -.5) @ regularized_power(cov_s, GAMMA, .5)
        coral[:, active] += centered[:, active] @ transform
    slopes = [weights(ridge, a) for a in GRID]
    for method, states in zip(METHODS, (both, parcel, coral)):
        design = states - ridge.mx
        for alpha, w in zip(GRID, slopes):
            predictions = design @ w + ridge.my
            valid, test = np.split(predictions, [len(xval)])
            validation_mse = np.mean((valid-yval)**2)
            mtest = test.mean(axis=0)
            centered_test = test - mtest
            var = np.mean(np.mean(centered_test**2, axis=0)/vy)
            cov = np.mean(np.mean(centered_test*centered_y, axis=0)/vy)
            bias = np.mean((mtest-my)**2/vy)
            recall = 1-np.mean(np.mean((test-ytest)**2, axis=0)/vy)
            yield dict(alpha=alpha, method=method, validation_mse=validation_mse, repeat_r2=recall,
                       input_covariance=cov, prediction_variance=var, squared_bias=bias)


def score(hdf, reference):
    ids, nki, hashes = matched_matrices(hdf, reference)
    bnu, bnu_ids, _ = read_graphs("bnu1")
    settings = [("nki_"+name, ids, graphs) for name, graphs in nki.items()]
    settings.append(("beijing", bnu_ids, bnu))
    rows = []
    for dataset, people, graphs in settings:
        nets = [(pilot.reservoir(s,.90), pilot.reservoir(t,.90)) for s,t in zip(*graphs)]
        for key in MAP_KEYS:
            mapping = pilot.input_map(graphs.shape[-1], key)
            for i, (s,t) in enumerate(nets):
                train = 10000+i
                for row in case_scores(s,t,mapping,train,train+len(people)):
                    rows.append(dict(dataset=dataset,target_id=str(people[i]),map_key=key,**row))
            print(dataset, "map", key, flush=True)
    return pd.DataFrame(rows),hashes


def verify_scores(frame):
    prior_dir = ROOT/"results/alignment-penalty-selection"
    archive = pd.read_csv(prior_dir/"validation_scores.csv",dtype={"target_id":str}).set_index(KEY).sort_index()
    test = pd.read_csv(ROOT/"results/matched-penalty-diagnostic/participant_map.csv",dtype={"target_id":str}).set_index(KEY).sort_index()
    common = frame[frame.alpha.isin([1,10])].set_index(KEY).sort_index()
    # Treat integer and float encodings of the same relative penalty as equivalent.
    assert common.index.equals(archive.index) and common.index.equals(test.index)
    assert len(frame)==19260 and not frame.duplicated(KEY).any()
    assert np.isfinite(frame[OUTCOMES+["validation_mse"]].to_numpy()).all()
    errors = dict(common_validation_mse=float((common.validation_mse-archive.validation_mse).abs().max()),
                  common_repeat_r2=float((common.repeat_r2-test.repeat_r2).abs().max()),
                  prediction_identity=float((frame.repeat_r2-2*frame.input_covariance
                                             +frame.prediction_variance+frame.squared_bias).abs().max()))
    assert max(errors.values())<1e-10, errors
    return errors


def select(counts, val):
    """Choose by donor validation independently for each evaluated identity, map and method."""
    donor_sum = np.einsum("bi,imja->bmja",counts,val)
    held_out = counts[:,:,None,None,None]*val[None,:,:,:,:]
    return np.argmin(donor_sum[:,None,:,:,:]-held_out,axis=-1)


def selected(values, indices):
    """Extract outcome cells for each draw, identity, map and method."""
    _,n,m,j = indices.shape
    return values[np.arange(n)[None,:,None,None],np.arange(m)[None,None,:,None],
                  np.arange(j)[None,None,None,:],indices]


def contrast(values):
    c=values[...,METHODS.index("coral"),:]-values[...,METHODS.index("parcel"),:]
    return np.stack([-2*c[...,1],c[...,2],c[...,3],-c[...,0]],axis=-1)


def statistic(values, samples):
    lo,hi=np.quantile(samples,[.025,.975])
    return dict(mean=float(np.mean(values)),lower=float(lo),upper=float(hi))


def analyze(frame):
    perfs, comps, moments, choices = [], [], [], []
    fixed = frame.groupby(["dataset","method","alpha"],as_index=False)[["repeat_r2","validation_mse"]].mean()
    for dataset, group in frame.groupby("dataset"):
        people = sorted(group.target_id.unique())
        n=len(people)
        idx=pd.MultiIndex.from_product([people,MAP_KEYS,METHODS,GRID],names=["target_id","map_key","method","alpha"])
        profile=group.set_index(idx.names).reindex(idx)
        assert profile.validation_mse.notna().all()
        shape=(n,len(MAP_KEYS),len(METHODS),len(GRID))
        val=profile.validation_mse.to_numpy().reshape(shape)
        vals=profile[OUTCOMES].to_numpy().reshape(*shape,len(OUTCOMES))
        picks=select(np.ones((1,n),int),val)
        chosen=selected(vals,picks)[0]
        for i, person in enumerate(people):
            # Verify every choice directly from the explicit donor set.
            check=val[np.arange(n)!=i].mean(axis=0).argmin(axis=-1)
            np.testing.assert_array_equal(check,picks[0,i])
            for m,key in enumerate(MAP_KEYS):
                for j,method in enumerate(METHODS):
                    choices.append(dict(dataset=dataset,target_id=person,map_key=key,method=method,
                                        alpha=GRID[check[m,j]],**dict(zip(OUTCOMES,chosen[i,m,j]))))
        means=chosen.mean(axis=1)
        sample=np.random.default_rng(SEED).integers(n,size=(DRAWS,n))
        counts=np.zeros((DRAWS,n),dtype=int)
        np.add.at(counts,(np.arange(DRAWS)[:,None],sample),1)
        assert counts.max()<n
        estimates=[]
        for start in range(0,DRAWS,50):
            batch=counts[start:start+50]
            selection=select(batch,val)
            evaluated=selected(vals,selection).mean(axis=2)
            estimates.append(np.einsum("bi,bijq->bjq",batch,evaluated)/n)
        boot=np.concatenate(estimates)
        for j,method in enumerate(METHODS):
            perfs.append(dict(dataset=dataset,method=method,n_people=n,**statistic(means[:,j,0],boot[:,j,0])))
        diff=contrast(means)
        draws=contrast(boot)
        np.testing.assert_allclose(draws[:,:3].sum(axis=1),draws[:,3],atol=1e-11)
        comps.append(dict(dataset=dataset,comparison="coral_minus_parcel",n_people=n,
                          **statistic(-diff[:,3],-draws[:,3])))
        for i,metric in enumerate(MOMENTS):
            moments.append(dict(dataset=dataset,metric=metric,n_people=n,**statistic(diff[:,i],draws[:,i])))
    choices=pd.DataFrame(choices)
    counts=choices.groupby(["dataset","method","alpha"]).size().rename("participant_maps")
    counts=counts.reindex(pd.MultiIndex.from_product([sorted(frame.dataset.unique()),METHODS,GRID],
                          names=counts.index.names),fill_value=0).reset_index()
    maps=choices.groupby(["dataset","map_key","method","alpha"],as_index=False).size().rename(columns={"size":"participants"})
    return dict(fixed_cells=fixed,performance=pd.DataFrame(perfs),contrasts=pd.DataFrame(comps),
                choices=choices,selection_counts=counts,map_selection_counts=maps,selected_moments=pd.DataFrame(moments))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"data/nki/inputs.h5")
    parser.add_argument("--reference",type=Path,default=ROOT/"data/nki/nki_reference.npz")
    parser.add_argument("--output",type=Path,default=ROOT/"results/alignment-penalty-grid")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    frame,hashes=score(args.source,args.reference)
    errors=verify_scores(frame)
    results=analyze(frame)
    frame.to_csv(args.output/"participant_map_scores.csv.gz",index=False,
                 compression={"method":"gzip","mtime":0,"compresslevel":5})
    for name,table in results.items():
        table.to_csv(args.output/(name+".csv"),index=False)
    metadata=dict(candidates=GRID.tolist(),datasets=3,cohorts=2,total_scored_rows=len(frame),
                  checked_common_penalty_rows=6420,independently_checked_choices=len(results["choices"]),
                  calibration_role=CALIBRATION_ROLE,coral_shrinkage=GAMMA,
                  bootstrap_seed=SEED,bootstrap_draws=DRAWS,
                  absolute_check_errors=errors,nki_graph_hashes=hashes)
    (args.output/"validation.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    print(results["contrasts"].to_string(index=False))


if __name__=="__main__":
    main()
