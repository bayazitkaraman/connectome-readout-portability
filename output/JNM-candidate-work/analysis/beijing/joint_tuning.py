"""Beijing-only exploratory extension of the six-penalty alignment comparison."""
import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", type=Path, default=OUT.parents[3])
parser.add_argument("--output", type=Path, default=OUT)
parser.add_argument("--reuse", action="store_true", help="Read the existing participant-map scores")
args = parser.parse_args()
project = args.project.resolve()
sys.path.insert(0, str(project / "scripts"))
from matched_penalty_diagnostic import (
    CALIBRATION_N, CALIBRATION_ROLE, DRAWS, MAP_KEYS, SEED, covariance_spectrum,
    moment_map, pilot, read_graphs, regularized_power, weights,
)

ORIGINAL = np.array([.1, .3, 1., 3., 10., 30.])
RIDGES = np.r_[[multiple * 10.0**decade for decade in range(-8, -1)
                for multiple in (1., 3.)], ORIGINAL]
GAMMAS = (.001, .01, .1)
FRESH_ROLE = 937
METHODS = ("unaligned", "parcel", "coral_0.001", "coral_0.01", "coral_0.1")
COLS = ["repeat_r2", "input_covariance", "prediction_variance", "squared_bias"]


def evaluate(x, y, center, intercept, slopes):
    """Use centered second moments of the target to score all ridge fits."""
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x-mx, y-my
    vy = np.mean(yc**2, axis=0)
    cov_xx = xc.T @ xc / len(x)
    cov_xy = xc.T @ yc / len(x)
    bias = (mx-center) @ slopes + np.tile(intercept-my, len(RIDGES))
    cov = np.sum(slopes * np.tile(cov_xy, len(RIDGES)), axis=0)
    var = np.sum(slopes * (cov_xx @ slopes), axis=0)
    shape = (len(RIDGES), len(my))
    cov, var, bias2 = cov.reshape(shape), var.reshape(shape), bias.reshape(shape)**2
    mse = np.mean(vy + var - 2*cov + bias2, axis=1)
    scaled = [np.mean(item/vy, axis=1) for item in (cov, var, bias2)]
    cov_r2, var_r2, bias_r2 = scaled
    return mse, np.column_stack((2*cov_r2 - var_r2 - bias_r2, *scaled))


def test_set(target, mapping, stream, role):
    return pilot.combine([pilot.simulate(target, mapping, stream, role, pilot.TEST_N, rep)
                          for rep in range(pilot.TEST_STREAMS)])


def score_case(source, target, mapping, source_stream, repeat_stream):
    x, y = pilot.simulate(source, mapping, source_stream, 0, pilot.FIT_N)
    model = pilot.RidgeFamily.from_design((x, y))
    cal = pilot.simulate(target, mapping, repeat_stream, CALIBRATION_ROLE, CALIBRATION_N)[0]
    ms, mt, scale, silent_s, silent_t = moment_map(x, cal)
    varied = ~(silent_s | silent_t)
    original = np.column_stack([weights(model, a) for a in RIDGES])
    settings = [(METHODS[0], model.mx, original), (METHODS[1], mt, scale[:, None]*original)]
    assert np.array_equal(model.mx, ms)
    cov_s, cov_t = [covariance_spectrum((matrix-center)[:, varied])
                    for matrix, center in ((x, ms), (cal, mt))]
    for gamma in GAMMAS:
        transform = regularized_power(cov_t, gamma, -.5) @ regularized_power(cov_s, gamma, .5)
        eff = np.zeros_like(original)
        eff[varied] = transform @ original[varied]
        settings.append((f"coral_{gamma}", mt, eff))

    validation = pilot.simulate(target, mapping, repeat_stream, 1, pilot.VALID_N)
    archived = test_set(target, mapping, repeat_stream, 61)
    fresh = test_set(target, mapping, repeat_stream, FRESH_ROLE)
    assert not np.array_equal(fresh[1], archived[1])
    for method, center, slopes in settings:
        val_mse, _ = evaluate(*validation, center, model.my, slopes)
        _, prior = evaluate(*archived, center, model.my, slopes)
        _, new = evaluate(*fresh, center, model.my, slopes)
        for a, alpha in enumerate(RIDGES):
            yield dict(method=method, alpha=alpha, validation_mse=val_mse[a],
                       **dict(zip(["archived_"+c for c in COLS], prior[a])),
                       **dict(zip(["fresh_"+c for c in COLS], new[a])))


def score():
    graphs, ids, _ = read_graphs("bnu1")
    assert len(ids) == 57 and len(set(ids)) == 57
    pairs = [(pilot.reservoir(s, .9), pilot.reservoir(t, .9)) for s,t in zip(*graphs)]
    rows = []
    for key in MAP_KEYS:
        mapping = pilot.input_map(graphs.shape[-1], key)
        for i, ((s, t), person) in enumerate(zip(pairs, ids)):
            for row in score_case(s, t, mapping, 10000+i, 10000+i+len(ids)):
                rows.append(dict(target_id=str(person), map_key=key, **row))
        print("Finished Beijing map", key, flush=True)
    return pd.DataFrame(rows)


def verify(frame):
    key = ["target_id","map_key","method","alpha"]
    original = pd.read_csv(project/"results/alignment-penalty-grid/participant_map_scores.csv.gz",
                           dtype={"target_id":str}).query("dataset=='beijing'").copy()
    original.method = original.method.replace({"coral":"coral_0.01"})
    merged = original.merge(frame, on=key, validate="one_to_one", suffixes=("_old",""))
    assert len(merged)==len(original)==10260
    errors = {c:float(np.max(np.abs(merged[c]-merged["archived_"+c]))) for c in COLS}
    errors["validation_mse"] = float(np.max(np.abs(merged.validation_mse-merged.validation_mse_old)))
    assert max(errors.values()) < 1.e-9, errors
    assert len(frame)==57*10*len(METHODS)*len(RIDGES) and not frame.duplicated(key).any()
    assert np.isfinite(frame.select_dtypes(include=np.number).to_numpy()).all()
    return errors


def choose(sets, validation, counts):
    result = []
    n, m, total = validation.shape
    totals = (counts @ validation.reshape(n, -1)).reshape(-1, m, total)
    for name, candidates in sets.items():
        donor_sum = totals[:, :, candidates][:, None]
        other = donor_sum - counts[:,:,None,None]*validation[:,:,candidates]
        result.append(candidates[np.argmin(other, axis=-1)])
    return np.stack(result, axis=3)


def analyze(frame, output):
    people = sorted(frame.target_id.unique())
    n, m = len(people), len(MAP_KEYS)
    keys = list(pd.MultiIndex.from_product([METHODS, RIDGES]))
    sets = {name: np.array([i for i,(method, a) in enumerate(keys) if method==name]) for name in METHODS}
    sets["coral_joint"] = np.array([i for i,(method, a) in enumerate(keys) if method.startswith("coral")])
    for name in ("parcel","coral_0.01"):
        sets[name+"_original_grid"] = np.array([i for i in sets[name] if keys[i][1] in ORIGINAL])
    names = list(sets)
    idx = pd.MultiIndex.from_product([people, MAP_KEYS, METHODS, RIDGES], names=["target_id","map_key","method","alpha"])
    ordered = frame.set_index(idx.names).reindex(idx)
    validation = ordered.validation_mse.to_numpy().reshape(n,m,len(keys))
    lookup = [np.arange(n)[:,None,None], np.arange(m)[None,:,None]]
    outcomes = ordered[[w+"_"+c for w in ("fresh","archived") for c in COLS]].to_numpy().reshape(n,m,len(keys),-1)
    point = choose(sets, validation, np.ones((1,n),int))[0]
    scored = outcomes[lookup[0],lookup[1],point]
    rows=[]
    for i, person in enumerate(people):
        direct = validation[np.arange(n)!=i].mean(axis=0)
        for j,name in enumerate(names):
            inds=sets[name]
            choice=inds[direct[:,inds].argmin(axis=1)]
            np.testing.assert_array_equal(choice,point[i,:,j])
            for k,map_key in enumerate(MAP_KEYS):
                method,alpha=keys[choice[k]]
                arr = scored[i,k,j]
                rows.append(dict(target_id=person,map_key=map_key,procedure=name,method=method,alpha=alpha,
                                 **dict(zip([w+"_"+c for w in ("fresh","archived") for c in COLS], arr))))
    choices=pd.DataFrame(rows)
    choices.to_csv(output/"choices.csv", index=False)
    choices.groupby(["procedure","method","alpha"]).size().rename("participant_maps").to_csv(output/"counts.csv")
    frame.groupby(["method","alpha"])[["validation_mse","archived_repeat_r2","fresh_repeat_r2"]].mean().to_csv(output/"fixed_cells.csv")
    sample = np.random.default_rng(SEED).integers(n, size=(DRAWS,n))
    counts=np.zeros((DRAWS,n),int)
    np.add.at(counts,(np.arange(DRAWS)[:,None],sample),1)
    assert np.all(counts.max(axis=1)<n)
    means = scored.mean(axis=(0,1))
    boot = []
    for start in range(0,DRAWS,32):
        batch=counts[start:start+32]
        ids=choose(sets, validation, batch)
        values=outcomes[lookup[0],lookup[1],ids].mean(axis=2)
        boot.append(np.einsum("bi,bijq->bjq",batch,values)/n)
    dist=np.concatenate(boot)
    rows=[]
    def add(group, name, means, draws):
        lo, hi=np.quantile(draws,[.025,.975],axis=0)
        for i,col in enumerate([w+"_"+c for w in ("fresh","archived") for c in COLS]):
            rows.append(dict(type=group,procedure=name,metric=col,mean=means[i],lower=lo[i],upper=hi[i]))
    for j,name in enumerate(names):
        add("performance",name,means[j],dist[:,j])
        ref = names.index("parcel_original_grid" if name.endswith("_original_grid") else "parcel")
        if name.startswith("coral"):
            add("minus_parcel",name,means[j]-means[ref],dist[:,j]-dist[:,ref])
    summary=pd.DataFrame(rows)
    summary.to_csv(output/"estimates.csv",index=False)
    orig=summary.query("type=='minus_parcel' and procedure=='coral_0.01_original_grid' and metric=='archived_repeat_r2'")
    ref=pd.read_csv(project/"results/alignment-penalty-grid/contrasts.csv").query("dataset=='beijing'")
    np.testing.assert_allclose(orig[["mean","lower","upper"]].values,ref[["mean","lower","upper"]].values,atol=1e-10)
    return summary


def main():
    output=args.output
    output.mkdir(exist_ok=True,parents=True)
    path=output/"candidate_scores.csv.gz"
    if args.reuse:
        frame=pd.read_csv(path,dtype={"target_id":str},float_precision="round_trip")
    else:
        frame=score()
        frame.to_csv(path,index=False,compression={"method":"gzip","compresslevel":5,"mtime":0})
    errors=verify(frame)
    summary=analyze(frame,output)
    meta = dict(ridges=RIDGES.tolist(),shrinkage=list(GAMMAS),archived_role=61,fresh_role=FRESH_ROLE,
                bootstrap_seed=SEED,draws=DRAWS,archived_rows_checked=10260,max_errors=errors)
    (output/"verification.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(summary.query("metric=='fresh_repeat_r2'").to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
