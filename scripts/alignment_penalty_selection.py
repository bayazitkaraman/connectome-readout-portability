"""Choose a ridge penalty separately for each alignment using other participants."""
import argparse
import json
from pathlib import Path

from matched_penalty_diagnostic import (
    CALIBRATION_N, CALIBRATION_ROLE, DRAWS, FIXED, GAMMA, MAP_KEYS, METHODS, ROOT, SEED,
    covariance_spectrum, matched_matrices, moment_map, pilot, read_graphs,
    regularized_power, weights,
)
import numpy as np
import pandas as pd

KEY = ["dataset", "target_id", "map_key", "method", "alpha"]
RULES = ("descriptive_best", "validation_pooled", "validation_mapwise", "test_loo_pooled")


def validation_scores(hdf, reference):
    ids, graphs, hashes = matched_matrices(hdf, reference)
    b_graphs, b_ids, _ = read_graphs("bnu1")
    datasets = [("nki_"+method, ids, pair) for method,pair in graphs.items()]
    datasets.append(("beijing", b_ids, b_graphs))
    rows = []
    for dataset, people, pair in datasets:
        nets = [(pilot.reservoir(s,.90),pilot.reservoir(t,.90)) for s,t in zip(*pair)]
        for key in MAP_KEYS:
            mapping = pilot.input_map(pair.shape[-1], key)
            for index,(src,tgt) in enumerate(nets):
                train_stream = 10000 + index
                repeat_stream = train_stream + len(people)
                x,y = pilot.simulate(src, mapping, train_stream, 0, pilot.FIT_N)
                model = pilot.RidgeFamily.from_design((x,y))
                cal,_ = pilot.simulate(tgt, mapping, repeat_stream, CALIBRATION_ROLE, CALIBRATION_N)
                src_mean,tgt_mean,scale,const_s,const_t = moment_map(x,cal)
                active = ~(const_s | const_t)
                val,labels = pilot.simulate(tgt, mapping, repeat_stream, 1, pilot.VALID_N)
                centered = val - tgt_mean
                parcel = src_mean + centered*scale
                coral = np.broadcast_to(src_mean,val.shape).copy()
                if active.any():
                    source_cov = covariance_spectrum((x-src_mean)[:,active])
                    target_cov = covariance_spectrum((cal-tgt_mean)[:,active])
                    transform = regularized_power(target_cov,GAMMA,-.5) @ regularized_power(source_cov,GAMMA,.5)
                    coral[:,active] += centered[:,active] @ transform
                for alpha in FIXED:
                    w = weights(model,alpha)
                    for name,states in zip(METHODS,(val,parcel,coral)):
                        errors = (states-model.mx) @ w + model.my - labels
                        rows.append(dict(dataset=dataset,target_id=str(people[index]),map_key=key,
                                         method=name,alpha=alpha,validation_mse=np.mean(errors**2)))
            print(dataset, "map", key, flush=True)
    scores = pd.DataFrame(rows)
    assert len(scores) == 6420 and np.isfinite(scores.validation_mse).all()
    return scores, hashes


def verify_validation(scores):
    native = pd.read_csv(ROOT/"results/headline-robustness/validation.csv.gz", dtype={"target_id":str})
    native = native[native.setting.str.startswith("map_") & native.alpha.isin(FIXED)].copy()
    native["dataset"] = native.cohort.map({"nki":"nki_deterministic","bnu1":"beijing"})
    prob = pd.read_csv(ROOT/"results/nki-paired-pipelines/tuning.csv.gz", dtype={"target_id":str})
    prob = prob[prob.pipeline.eq("probabilistic") & prob.alpha.isin(FIXED)].assign(dataset="nki_probabilistic")
    cols = ["dataset","target_id","map_key","alpha"]
    archived = pd.concat([native,prob],ignore_index=True)
    archived["alpha"] = archived.alpha.astype(int)
    archived = archived.set_index(cols).sort_index()
    replay = scores[scores.method.eq("unaligned")].set_index(cols).sort_index()
    pd.testing.assert_index_equal(archived.index,replay.index)
    err = float((archived.validation_mse - replay.validation_mse).abs().max())
    assert err < 1e-11
    return err


def verify_choices(frame, choices):
    """Reconstruct every held-out choice directly from explicit donor subsets."""
    checked = 0
    for (dataset, method), group in frame.groupby(["dataset", "method"]):
        people = sorted(group.target_id.unique())
        actual = choices[(choices.dataset==dataset) & (choices.method==method)].set_index(
            ["target_id","rule","map_key"]).alpha.sort_index()
        for person in people:
            donors = group[group.target_id!=person]
            assert donors.target_id.nunique()==len(people)-1
            pooled_val = donors.groupby("alpha").validation_mse.mean().idxmin()
            pooled_score = donors.groupby("alpha").repeat_r2.mean().idxmax()
            map_val = donors.groupby(["map_key","alpha"]).validation_mse.mean().unstack().idxmin(axis=1)
            for rule,expected in (("validation_pooled", pooled_val),
                                  ("test_loo_pooled", pooled_score),("validation_mapwise",map_val)):
                selected = actual.loc[person,rule].sort_index()
                assert (selected==expected).all()
                checked += len(selected)
    return checked


def summarize(values, draws, conditional):
    lo,hi = np.quantile(draws,[.025,.975])
    clo,chi = np.quantile(conditional,[.025,.975])
    return dict(mean=values.mean(), lower=lo, upper=hi, conditional_lower=clo, conditional_upper=chi,
                n_people=len(values))


def choose(counts, losses, pooled):
    # Shape of losses: people × maps × methods, alpha-1 loss minus alpha-10 loss.
    # Remove all bootstrap copies of each held-out identity. Remaining positive
    # differences select alpha 10. Exact ties select the first candidate (alpha 1).
    donor_total = np.einsum("bi,imj->bmj",counts,losses)
    held_out = counts[:,:,None,None] * losses[None,:,:,:]
    delta = donor_total[:,None,:,:] - held_out
    if pooled:
        delta = delta.mean(axis=2,keepdims=True)
    return delta > 0


def analyze(frame):
    cells,performance,contrasts,choices,counts_rows = [],[],[],[],[]
    for dataset,records in frame.groupby("dataset"):
        people = sorted(records.target_id.unique())
        index = pd.MultiIndex.from_product([people, MAP_KEYS, METHODS, FIXED],
                                           names=["target_id","map_key","method","alpha"])
        data = records.set_index(index.names).reindex(index)
        assert data[["repeat_r2","validation_mse"]].notna().all().all()
        shape = (len(people),len(MAP_KEYS),len(METHODS),len(FIXED))
        test = data.repeat_r2.to_numpy().reshape(shape)
        val = data.validation_mse.to_numpy().reshape(shape)
        n = len(people)
        rng = np.random.default_rng(SEED)
        sample = rng.integers(n,size=(DRAWS,n))
        counts = np.zeros((DRAWS,n),dtype=int)
        np.add.at(counts,(np.arange(DRAWS)[:,None],sample),1)
        assert counts.max() < n and (counts.sum(axis=1)==n).all()
        method_cells = test.mean(axis=1)
        for j,method in enumerate(METHODS):
            for k,alpha in enumerate(FIXED):
                values = method_cells[:,j,k]
                boot = counts @ values / n
                cells.append(dict(dataset=dataset, method=method, alpha=alpha,
                                  **summarize(values, boot, boot)))
        for rule in RULES:
            if rule=="descriptive_best":
                chosen = test.mean(axis=(0,1)).argmax(axis=-1).astype(bool)
            else:
                # Other-person observed R² is evaluated as a separate reference.
                loss = -test if rule=="test_loo_pooled" else val
                diff = loss[:,:,:,0] - loss[:,:,:,1]
                pooled = rule!="validation_mapwise"
                chosen = choose(np.ones((1,n),dtype=int),diff,pooled)[0]
            chosen = np.broadcast_to(chosen,(n,len(MAP_KEYS),len(METHODS)))
            selected = np.where(chosen,test[:,:,:,1],test[:,:,:,0])
            values = selected.mean(axis=1)
            boot_fixed = counts @ values / n
            if rule=="descriptive_best":
                boot = boot_fixed
            else:
                estimates = []
                for start in range(0,DRAWS,250):
                    batch = counts[start:start+250]
                    c = choose(batch,diff,pooled)
                    selected_draw = np.where(c,test[None,:,:,:,1],test[None,:,:,:,0]).mean(axis=2)
                    estimates.append(np.einsum("bi,bij->bj",batch,selected_draw) / n)
                boot = np.concatenate(estimates)
            for j,method in enumerate(METHODS):
                performance.append(dict(dataset=dataset,rule=rule,method=method,
                                        **summarize(values[:,j],boot[:,j],boot_fixed[:,j])))
                for a,alpha in enumerate(FIXED):
                    counts_rows.append(dict(dataset=dataset,rule=rule,method=method,alpha=alpha,
                                            participant_maps=int((chosen[:,:,j]==a).sum())))
                for i,person in enumerate(people):
                    for m,key in enumerate(MAP_KEYS):
                        a = int(chosen[i,m,j])
                        choices.append(dict(dataset=dataset,rule=rule,target_id=person,map_key=key,method=method,
                                            alpha=FIXED[a], repeat_r2=selected[i,m,j]))
            coral,parcel = METHODS.index("coral"), METHODS.index("parcel")
            contrasts.append(dict(dataset=dataset,rule=rule,
                                  **summarize(values[:,coral]-values[:,parcel],
                                              boot[:,coral]-boot[:,parcel],boot_fixed[:,coral]-boot_fixed[:,parcel])))
    return {name:pd.DataFrame(rows) for name,rows in (("recall_cells",cells),("performance",performance),
                ("contrasts",contrasts),("choices",choices),("selection_counts",counts_rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"data/nki/inputs.h5")
    parser.add_argument("--reference",type=Path,default=ROOT/"data/nki/nki_reference.npz")
    parser.add_argument("--output",type=Path,default=ROOT/"results/alignment-penalty-selection")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    val,hashes = validation_scores(args.source,args.reference)
    check = verify_validation(val)
    val.to_csv(args.output/"validation_scores.csv",index=False)
    test = pd.read_csv(ROOT/"results/matched-penalty-diagnostic/participant_map.csv",dtype={"target_id":str})
    merged = val.merge(test[KEY+["repeat_r2"]],on=KEY,validate="one_to_one")
    assert len(merged) == len(val)==len(test)
    tables = analyze(merged)
    choice_check = verify_choices(merged,tables["choices"])
    for name,table in tables.items():
        table.to_csv(args.output/(name+".csv"),index=False)
    metadata = dict(bootstrap_seed=SEED, bootstrap_draws=DRAWS, alpha_candidates=list(FIXED),
                    target_val_role=1, target_calibration_role=CALIBRATION_ROLE,target_test_role=61,
                    validation_length=pilot.VALID_N, validation_rows=len(val),
                    prior_unaligned_rows=int(val.method.eq("unaligned").sum()), prior_max_abs_mse_error=check,
                    independently_verified_held_out_choices=choice_check,nki_graph_hashes=hashes)
    (args.output/"validation.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    print(tables["contrasts"].to_string(index=False))


if __name__=="__main__":
    main()
