"""Paired comparison of frozen recall on NKI deterministic and probabilistic tractograms."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from prepare_nki import digest
from headline_robustness import GRID, MAP_KEYS, pilot, weights

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = "9e084ace6509de76e35adba79319ce5aa2b53f299e1d9898fb6e7fd84ec28e8f"
TERMS = ["overall", "regional", "joint", "cross"]
SCORES = ["source_r2", "repeat_r2", "total", *TERMS]
METHODS = ["unaligned", "parcel", "coral"]
PIPELINES = ["deterministic", "probabilistic"]
BOOT_SEED = 20261129
N_BOOT = 10_000


def matched_matrices(hdf, reference):
    # Only the exact published HDF is trusted by pandas' object reader.
    if digest(hdf, "sha256") != SOURCE_SHA256:
        raise ValueError("Unexpected Kiar v1 source SHA-256.")
    with np.load(reference, allow_pickle=False) as f:
        ids, labels, halves, det = [f[k] for k in ("subjects", "session_labels", "halves", "weights")]
    assert len(ids) == 25 and list(ids) == sorted(set(ids)) and list(halves) == ["odd", "even"]
    assert det.shape == (2, 2, 25, 83, 83) and labels.shape == (2, 25)
    frame = pd.read_hdf(hdf, key="graphs")
    ref = frame.loc[frame.simulation.eq("ref")]
    keys = ["subject", "session", "directions"]
    mapping = {}
    graph_hashes = {}
    for label, name in zip(["det","prob"], PIPELINES):
        group = ref.loc[ref.pipeline.eq(label)].set_index(keys, verify_integrity=True).graph
        assert len(group) == 100
        full = np.empty_like(det, dtype=float)
        for h, half in enumerate(halves):
            for v in range(2):
                for i, subject in enumerate(ids):
                    full[h, v, i] = group.loc[(subject, labels[v,i], half)]
        if name == "deterministic":
            np.testing.assert_array_equal(full, det)
        if not (np.isfinite(full).all() and (full >= 0).all()
                and np.array_equal(full, full.swapaxes(-1, -2))):
            raise ValueError(f"Invalid reference matrix for {name}.")
        graph_hashes[name] = hashlib.sha256(np.asarray(full, dtype="<f8").tobytes()).hexdigest()
        odd = full[0].copy()
        diag = np.arange(odd.shape[-1])
        odd[..., diag, diag] = 0
        mapping[name] = odd
    assert graph_hashes["deterministic"] != graph_hashes["probabilistic"]
    return ids, mapping, graph_hashes


def validation_path(networks, mapping):
    losses = []
    for i, (source, target) in enumerate(networks):
        train = pilot.simulate(source, mapping, 10000+i, 0, pilot.FIT_N)
        model = pilot.RidgeFamily.from_design(train)
        xv, yv = pilot.simulate(target, mapping, 10000+i+len(networks), 1, pilot.VALID_N)
        x = xv - model.mx
        y = yv - model.my
        losses.append([np.mean((x @ weights(model, a) - y)**2) for a in GRID])
    losses = np.asarray(losses)
    assert np.isfinite(losses).all()
    selected = [GRID[np.argmin(losses[np.arange(len(networks)) != i].mean(axis=0))]
                for i in range(len(networks))]
    return losses, selected


def evaluate(ids, graphs):
    from aligned_loss_diagnostic import score_pair
    scores = []
    validation = []
    for name in PIPELINES:
        nets = [(pilot.reservoir(s, .90), pilot.reservoir(t, .90))
                for s, t in zip(*graphs[name])]
        for key in MAP_KEYS:
            mapping = pilot.input_map(83, key)
            losses, selected = validation_path(nets, mapping)
            for i, (s, t) in enumerate(nets):
                meta = dict(pipeline=name, target_id=str(ids[i]), map_key=key)
                validation.extend(dict(**meta, alpha=a, validation_mse=mse)
                                  for a, mse in zip(GRID, losses[i]))
                trial = score_pair(s, t, mapping, 10000+i, 10000+i+len(ids), selected[i])
                for row in trial:
                    scores.append(dict(**meta, alpha=selected[i], source_train_stream=10000+i,
                                       target_stream=10000+i+len(ids), **row))
            print(f"{name} map {key} complete", flush=True)
    frame, tuning = pd.DataFrame(scores), pd.DataFrame(validation)
    assert len(frame) == 1500 and len(tuning) == 9500
    assert not frame.duplicated(["pipeline","target_id","map_key","method"]).any()
    assert set(frame.method) == set(METHODS) and np.isfinite(frame[SCORES]).all().all()
    return frame, tuning


def estimates():
    draws = np.random.default_rng(BOOT_SEED).integers(25, size=(N_BOOT, 25))

    def calc(values, denom=None):
        values = np.asarray(values, dtype=float)
        assert values.shape == (25,) and np.isfinite(values).all()
        point = values.mean()
        boot = values[draws].mean(axis=1)
        if denom is not None:
            denom = np.asarray(denom, dtype=float)
            point = point / denom.mean() * 100.
            boot = boot / denom[draws].mean(axis=1) * 100.
        lo, hi = np.quantile(boot, [.025,.975])
        return dict(mean=point, lower=lo, upper=hi, n_people=25,
                    n_negative=int((values < 0).sum()), n_positive=int((values > 0).sum()))
    return calc


def summarize(scores):
    keys = ["pipeline","target_id","method"]
    people = scores.groupby(keys, as_index=False, sort=True)[SCORES].mean()
    assert len(people) == 150 and scores.groupby(keys).size().eq(10).all()
    summary, contrasts = [], []
    calc = estimates()
    sets = [("ten_maps",people)] + [(f"map_{k}",g) for k,g in scores.groupby("map_key")]
    for setting, part in sets:
        groups = {}
        for (pipe, method), group in part.groupby(["pipeline","method"]):
            group = group.set_index("target_id").sort_index()
            groups[pipe,method] = group
            for m in SCORES:
                entry = dict(pipeline=pipe, method=method, setting=setting)
                summary.append(dict(**entry, metric=m, **calc(group[m])))
                if m in TERMS:
                    summary.append(dict(**entry, metric=m+"_share_pct", **calc(group[m],group.total)))
        for method in METHODS:
            prob, det = groups["probabilistic",method], groups["deterministic",method]
            pd.testing.assert_index_equal(prob.index,det.index)
            for m in SCORES:
                contrasts.append(dict(comparison="probabilistic_minus_deterministic", method=method,
                                      setting=setting, metric=m, **calc(prob[m]-det[m])))
        for left, right in [("parcel","unaligned"),("coral","unaligned"),("parcel","coral")]:
            paired = {}
            for pipe in PIPELINES:
                a,b=groups[pipe,left],groups[pipe,right]
                pd.testing.assert_index_equal(a.index,b.index)
                paired[pipe] = a[SCORES]-b[SCORES]
            paired["probabilistic_minus_deterministic"] = paired["probabilistic"]-paired["deterministic"]
            for pipe, delta in paired.items():
                for m in ["repeat_r2","total",*TERMS]:
                    contrasts.append(dict(comparison=pipe,method=left+"_minus_"+right,
                                          setting=setting,metric=m,**calc(delta[m])))
    return people, pd.DataFrame(summary), pd.DataFrame(contrasts)


def verify(rows, tuning):
    keys = ["target_id","map_key"]
    det = rows[rows.pipeline.eq("deterministic")]
    aligned = pd.read_csv(ROOT/"results/coral-ten-maps/participant_map.csv", dtype={"target_id":str})
    aligned = aligned[aligned.cohort.eq("nki") & aligned.shrinkage.eq(.01)].set_index(keys).sort_index()
    reg = pd.read_csv(ROOT/"results/regional-noise/participant_map.csv",dtype={"target_id":str})
    reg = reg[reg.cohort.eq("nki")].set_index(keys).sort_index()
    errors = {}
    for method,ref_col in zip(METHODS,["untouched_r2","parcel_r2","coral_r2"]):
        vals = det[det.method.eq(method)].set_index(keys).sort_index()
        pd.testing.assert_index_equal(vals.index,aligned.index)
        np.testing.assert_array_equal(vals.alpha,aligned.alpha)
        for this,ref in [("source_r2","source_r2"),("repeat_r2",ref_col)]:
            errors[method+"_"+this] = float((vals[this]-aligned[ref]).abs().max())
        if method == "unaligned":
            for term,ref in zip(TERMS,["isotropic_loss","diagonal_minus_isotropic","spatial_minus_diagonal","repeat_minus_spatial"]):
                errors[term] = float((vals[term]-reg[ref]).abs().max())
    val = pd.read_csv(ROOT/"results/headline-robustness/validation.csv.gz", dtype={"target_id":str})
    val = val[val.cohort.eq("nki") & val.setting.str.startswith("map_")]
    a = val.set_index(keys+["alpha"]).sort_index().validation_mse
    b = tuning[tuning.pipeline.eq("deterministic")].set_index(keys+["alpha"]).sort_index().validation_mse
    pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_allclose(b,a,rtol=2e-11,atol=2e-11)
    errors["validation_mse_relative"] = float(((b-a).abs()/a.abs()).max())
    err = (rows.total-rows[TERMS].sum(axis=1)).abs().max()
    direct = (rows.total-(rows.source_r2-rows.repeat_r2)).abs().max()
    if max([*errors.values(),err,direct])>2e-10:
        raise AssertionError(f"Reference agreement failed: {errors}, {err}, {direct}")
    return errors, float(err), float(direct)


def independent_check(ids, graphs, scores):
    """Check selected cases using normal-equation ridge, matrix square roots and contractions."""
    from scipy.linalg import sqrtm
    from run_visit_portability_path import fresh_test
    top = 0.
    total_cases = 0
    for name in PIPELINES:
        for i in [0,len(ids)-1]:
            source, repeat = [pilot.reservoir(visit[i],.9) for visit in graphs[name]]
            for key in [10,19]:
                block = scores[(scores.target_id == ids[i]) & (scores.pipeline == name)
                               & (scores.map_key == key)].set_index("method")
                alpha = block.alpha.unique().item()
                mp = pilot.input_map(83,key)
                x,y = pilot.simulate(source,mp,10000+i,0,pilot.FIT_N)
                mx,my = x.mean(axis=0),y.mean(axis=0)
                centered=x-mx
                cov = centered.T @ centered / len(x)
                ridge = cov + alpha * cov.diagonal().mean() * np.eye(cov.shape[0])
                w=np.linalg.solve(ridge, centered.T @ (y-my)/len(x))
                stream=10000+i+len(ids)
                cal,_ = pilot.simulate(repeat, mp, stream, 219, 2352)
                active=(np.ptp(x,axis=0)>0) & (np.ptp(cal,axis=0)>0)
                mt=cal.mean(axis=0)
                xs,ys=fresh_test(source,mp,stream)
                xt,yt=fresh_test(repeat,mp,stream)
                np.testing.assert_array_equal(ys,yt)
                labels=ys[:,:len(pilot.DELAYS)]
                variance=labels.var(axis=0)
                source_errors=(xs-mx)@w+my-labels
                source_score=np.mean(1-(source_errors**2).mean(axis=0)/variance)
                parcel=np.broadcast_to(mx,xt.shape).copy()
                coral=parcel.copy()
                if active.any():
                    parcel[:,active]+=(xt-mt)[:,active]*(x.std(axis=0)[active]/cal.std(axis=0)[active])
                    covs = [np.atleast_2d(np.cov(a[:,active],rowvar=False,ddof=0)) for a in (x,cal)]
                    s,t=[.99*c + .01*c.diagonal().mean()*np.eye(len(c)) for c in covs]
                    transform = np.linalg.solve(sqrtm(t),sqrtm(s))
                    np.testing.assert_allclose(transform.imag, 0., atol=1e-12)
                    transform = transform.real
                    np.testing.assert_allclose(transform.T @ t @ transform, s, rtol=1e-9, atol=1e-12)
                    coral[:,active]+=(xt-mt)[:,active] @ transform
                for method,states in zip(METHODS,[xt,parcel,coral]):
                    y_hat=(states-mx)@w+my
                    score=np.mean(1-((y_hat-labels)**2).mean(axis=0)/variance)
                    delta=states-xs
                    d=delta.T@delta/len(delta)
                    iso=np.eye(len(d))*d.diagonal().mean()
                    diag=np.diag(d.diagonal())
                    loss=[np.mean(np.einsum("ik,ij,jk->k",w,a,w)/variance)
                          for a in (iso,diag-iso,d-diag)]
                    cross=2*np.mean(np.mean(source_errors*((y_hat-labels)-source_errors),axis=0)/variance)
                    actual=np.array([source_score,score,source_score-score,*loss,cross])
                    archived=block.loc[method,SCORES].to_numpy(float)
                    np.testing.assert_allclose(actual,archived,rtol=1e-10,atol=1e-11)
                    top=max(top,float(np.max(np.abs(actual-archived))))
                    total_cases+=1
    return dict(participant_map_methods=total_cases,max_absolute_score_or_component_difference=top)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"data/nki/inputs.h5")
    parser.add_argument("--reference",type=Path,default=ROOT/"data/nki/nki_reference.npz")
    parser.add_argument("--output",type=Path,default=ROOT/"results/nki-paired-pipelines")
    args = parser.parse_args()
    ids, graphs, hashes = matched_matrices(args.source,args.reference)
    rows, tuning = evaluate(ids,graphs)
    checks, closure, direct = verify(rows,tuning)
    independent = independent_check(ids, graphs, rows)
    people, summ, cont = summarize(rows)
    args.output.mkdir(exist_ok=True,parents=True)
    for name,table in [("participant_map",rows),("participant_mean",people),("summary",summ),("contrasts",cont)]:
        table.to_csv(args.output/(name+".csv"),index=False)
    tuning.to_csv(args.output/"tuning.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    record = dict(archive_sha256=SOURCE_SHA256, reference_graph_hashes=hashes,
                  primary_nki_participants=25,reference_matrices_per_pipeline=100, direction_half="odd",
                  radius=.90,map_keys=list(MAP_KEYS),relative_penalties=GRID.tolist(),bootstrap_seed=BOOT_SEED,
                  bootstrap_draws=N_BOOT,conditional_on="fixed maps, streams, shrinkage and held-out ridge selections; participants resampled in pairs",
                  n_repeated_measures_per_pipeline_method=250, deterministic_replay_agreement=checks,
                  max_abs_four_term_closure=closure,max_abs_total_direct_loss_difference=direct,
                  independent_numerical_check=independent)
    (args.output/"validation.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
