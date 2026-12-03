"""Score all native scan pairs before and after alignment at common relative ridge penalties."""
import argparse
import json
from pathlib import Path

from coral_ten_maps import (
    CALIBRATION_N, CALIBRATION_ROLE, MAP_KEYS, covariance_spectrum, fresh_test, moment_map,
    pilot, read_graphs, regularized_power, r_squared, weights,
)
from nki_paired_pipelines import matched_matrices
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIXED = (1, 10)
METHODS = ("unaligned", "parcel", "coral")
TERMS = ["overall", "regional", "joint", "cross"]
METRICS = ["source_r2", "repeat_r2", "total", *TERMS]
GAMMA = .01
SEED = 20261129
DRAWS = 10_000
PAIR_KEY = ["dataset", "target_id", "map_key"]
METHOD_KEY = [*PAIR_KEY, "method"]


def selected_reference():
    native = pd.read_csv(ROOT / "results/aligned-loss-diagnostic/participant_map.csv", dtype={"target_id": str})
    beijing = native[native.cohort.eq("bnu1")].assign(dataset="beijing")
    nki = pd.read_csv(ROOT / "results/nki-paired-pipelines/participant_map.csv", dtype={"target_id": str})
    nki["dataset"] = "nki_" + nki.pipeline
    return pd.concat([beijing, nki], ignore_index=True).set_index(METHOD_KEY, verify_integrity=True).sort_index()


def score_at_penalties(source, target, mapping, source_id, target_id, penalties):
    train = pilot.simulate(source, mapping, source_id, 0, pilot.FIT_N)
    ridge = pilot.RidgeFamily.from_design(train)
    target_cal, _ = pilot.simulate(target, mapping, target_id, CALIBRATION_ROLE, CALIBRATION_N)
    ms, mt, scale, silent_s, silent_t = moment_map(train[0], target_cal)
    active = ~(silent_s | silent_t)
    if active.any():
        cov_s = covariance_spectrum((train[0]-ms)[:, active])
        cov_t = covariance_spectrum((target_cal-mt)[:, active])
        transform = regularized_power(cov_t, GAMMA, -.5) @ regularized_power(cov_s, GAMMA, .5)

    xs, ys = fresh_test(source, mapping, target_id)
    xt, yt = fresh_test(target, mapping, target_id)
    np.testing.assert_array_equal(ys, yt)
    y = ys[:, :len(pilot.DELAYS)]
    variance = y.var(axis=0)
    xt_centered = xt - mt
    parcel = ms + xt_centered * scale
    coral = np.broadcast_to(ms, xt.shape).copy()
    if active.any():
        coral[:, active] += xt_centered[:, active] @ transform
    # Each penalty sees the very same source, target and aligned held-out states.
    results = []
    for name, states in zip(METHODS, (xt, parcel, coral)):
        delta = states - xs
        second_moment = delta.T @ delta / len(y)
        power = second_moment.diagonal()
        for alpha in penalties:
            w = weights(ridge, alpha)
            src_pred = (xs - ridge.mx) @ w + ridge.my
            tgt_pred = (states - ridge.mx) @ w + ridge.my
            source_r2 = r_squared(y, src_pred)
            repeat_r2 = r_squared(y, tgt_pred)
            overall = np.mean(power.mean() * np.sum(w*w, axis=0) / variance)
            diagonal = np.mean((power @ (w*w)) / variance)
            spatial = np.mean(np.sum(w * (second_moment @ w), axis=0) / variance)
            cross = 2*np.mean(np.mean((src_pred-y)*(tgt_pred-src_pred), axis=0) / variance)
            loss = source_r2 - repeat_r2
            np.testing.assert_allclose(spatial+cross, loss, rtol=2e-11, atol=2e-12)
            results.append(dict(alpha=alpha, method=name, source_r2=source_r2, repeat_r2=repeat_r2,
                                overall=overall, regional=diagonal-overall, joint=spatial-diagonal,
                                cross=cross, total=loss))
    return results


def fixed_scores(source_file, ref_file, archived):
    ids, nki_graphs, hashes = matched_matrices(source_file, ref_file)
    bnu_graphs, bnu_ids, _ = read_graphs("bnu1")
    cases = [("nki_"+name, ids, values) for name,values in nki_graphs.items()]
    cases.append(("beijing", bnu_ids, bnu_graphs))
    logged = pd.read_csv(ROOT / "results/headline-robustness/input_maps.csv")
    records = []
    for name, people, graphs in cases:
        nets = [(pilot.reservoir(s,.90), pilot.reservoir(t,.90)) for s,t in zip(*graphs)]
        for key in MAP_KEYS:
            mapping = pilot.input_map(graphs.shape[-1], key)
            cohort = "bnu1" if name == "beijing" else "nki"
            input_rows = logged[logged.cohort.eq(cohort) & logged.map_key.eq(key)]
            expected = np.zeros(graphs.shape[-1])
            expected[input_rows.atlas_index_zero_based.to_numpy()] = input_rows.input_weight
            np.testing.assert_array_equal(mapping[0][0], expected)
            for i,(s,t) in enumerate(nets):
                identifier = str(people[i])
                original = archived.loc[(name,identifier,key,"unaligned")]
                source_stream = 10000+i
                target_stream = source_stream+len(people)
                assert (source_stream,target_stream) == (original.source_train_stream,original.target_stream)
                alphas = sorted({*FIXED, int(original.alpha)})
                for score in score_at_penalties(s,t,mapping,source_stream,target_stream,alphas):
                    records.append(dict(dataset=name, target_id=identifier, map_key=key,
                                        source_train_stream=source_stream, target_stream=target_stream, **score))
            print(f"{name} map {key} complete",flush=True)
    return pd.DataFrame(records), hashes


def verify(scored, archived):
    assert not scored.duplicated(METHOD_KEY + ["alpha"]).any()
    assert np.isfinite(scored[METRICS]).all().all()
    closure = float((scored[TERMS].sum(axis=1) - scored.total).abs().max())
    replay = scored.merge(archived[["alpha",*METRICS]].reset_index(), on=METHOD_KEY+["alpha"],
                          validate="one_to_one", suffixes=("", "_archived"))
    assert len(replay) == len(archived) == 3210
    errors = {metric:float((replay[metric]-replay[metric+"_archived"]).abs().max()) for metric in METRICS}
    selected = replay[replay.method.eq("unaligned")].groupby(["dataset","alpha"]).size()
    frame = scored[scored.alpha.isin(FIXED)].copy()
    assert len(frame) == 6420 and frame.groupby(["dataset","target_id","alpha","method"]).size().eq(10).all()
    assert frame.groupby(["dataset","method","map_key","target_id"]).alpha.nunique().eq(2).all()
    assert frame.groupby([*PAIR_KEY,"alpha"]).source_r2.nunique().eq(1).all()
    # A separate implementation calculated native fixed-alpha and transfer-selected unaligned
    # scores without any alignment code. It also reported the squared projection and cross term.
    previous = pd.read_csv(ROOT / "results/headline-robustness/people.csv", dtype={"target_id":str})
    previous = previous[previous.setting.str.startswith("map_") & previous.alpha.isin(FIXED)].copy()
    previous["dataset"] = previous.cohort.map({"nki":"nki_deterministic","bnu1":"beijing"})
    previous = previous.drop_duplicates([*PAIR_KEY,"alpha"])
    both = frame[frame.method.eq("unaligned")].merge(previous,on=[*PAIR_KEY,"alpha"],validate="one_to_one",
                                                     suffixes=("", "_native"))
    assert len(both) == len(previous)
    archived_native_errors = {
        "source_r2":float((both.source_r2-both.source_r2_native).abs().max()),
        "repeat_r2":float((both.repeat_r2-both.repeat_r2_native).abs().max()),
        "overall":float((both.overall-both.noise_loss).abs().max()),
        "projected_loss":float((both[TERMS[:3]].sum(axis=1)-both.projected_loss).abs().max()),
        "cross":float((both.cross-both.residual_cross_term).abs().max()),
    }
    assert max([closure,*errors.values(),*archived_native_errors.values()]) < 1e-10
    return frame, dict(method_rows=len(frame), same_penalty_selected_method_rows=len(replay),
                       extra_validation_only_methods=int((~scored.alpha.isin(FIXED)).sum()),
                       max_abs_loss_closure=closure, archived_selected_max_abs=errors,
                       prior_independent_native_cases=len(both), prior_native_max_abs=archived_native_errors,
                       selected_penalty_by_pairs=selected.rename("participant_maps").reset_index().to_dict("records"))


def comparisons(people):
    groups = {}
    for (name, alpha, method), sub in people.groupby(["dataset","alpha","method"]):
        groups[name,alpha,method] = sub.set_index("target_id")[METRICS].sort_index()
    for name,alpha in people[["dataset","alpha"]].drop_duplicates().itertuples(index=False,name=None):
        for left,right in (("coral","parcel"),("unaligned","parcel"),("unaligned","coral")):
            a = groups[name,alpha,left]
            b = groups[name,alpha,right]
            pd.testing.assert_index_equal(a.index,b.index)
            contrast = a-b
            np.testing.assert_allclose(contrast.total,-contrast.repeat_r2,atol=2e-12)
            np.testing.assert_allclose(contrast[TERMS].sum(axis=1),contrast.total,atol=2e-12)
            groups[name,alpha,left+"_minus_"+right] = contrast
    return groups


def summarize(frame):
    keys = ["dataset", "alpha", "target_id","method"]
    people = frame.groupby(keys, as_index=False)[METRICS].mean()
    groups = comparisons(people)
    summary, penalty_effects, pipeline_effects = [], [], []
    points, bootstraps = {}, {}

    def estimate(meta, metric, point, boot, people_values):
        lo,hi = np.quantile(boot,[.025,.975])
        return dict(**meta,metric=metric,mean=point,lower=lo,upper=hi,
                    n_negative=int((people_values<0).sum()) if people_values is not None else None,
                    n_positive=int((people_values>0).sum()) if people_values is not None else None)

    for (name, alpha, condition), values in groups.items():
        participants = len(values)
        draws = np.random.default_rng(SEED).integers(participants,size=(DRAWS,participants))
        point = values.mean().to_dict()
        boot = dict(zip(METRICS,values.to_numpy()[draws].mean(axis=1).T))
        if condition in METHODS:
            for term in TERMS:
                key = term+"_share_pct"
                point[key] = 100*point[term]/point["total"]
                boot[key] = 100*boot[term]/boot["total"]
        points[name,alpha,condition] = point
        bootstraps[name,alpha,condition] = boot
        for metric,value in point.items():
            meta = dict(dataset=name,alpha=alpha,comparison=condition,n_people=participants)
            row_values = values[metric] if metric in values else None
            summary.append(estimate(meta,metric,value,boot[metric],row_values))
    # Paired sampling is maintained across conditions and penalties: aligned participant
    # indices are sorted identically, and the reproducible draws are identical.
    def paired_difference(left,right,meta,result):
        a,b = groups[left],groups[right]
        pd.testing.assert_index_equal(a.index,b.index)
        meta["n_people"] = len(a)
        for metric,value in points[left].items():
            delta = value - points[right][metric]
            boot = bootstraps[left][metric]-bootstraps[right][metric]
            row_delta = a[metric]-b[metric] if metric in a else None
            result.append(estimate(meta,metric,delta,boot,row_delta))

    for dataset,alpha,condition in groups:
        if alpha == FIXED[1]:
            paired_difference((dataset,10,condition),(dataset,1,condition),
                              dict(dataset=dataset,contrast="alpha_10_minus_1",comparison=condition),penalty_effects)
        if dataset == "nki_probabilistic":
            paired_difference((dataset,alpha,condition),("nki_deterministic",alpha,condition),
                              dict(contrast="probabilistic_minus_deterministic",alpha=alpha,comparison=condition),
                              pipeline_effects)
    # Maps are repeated within participants. Map means are descriptive and are not treated as independent replicates.
    map_rows = []
    for key,segment in frame.groupby("map_key"):
        for (name,alpha,condition),v in comparisons(segment).items():
            estimates = v.mean().to_dict()
            if condition in METHODS:
                estimates.update({term+"_share_pct":100*estimates[term]/estimates["total"] for term in TERMS})
            map_rows.append(dict(dataset=name,map_key=key,alpha=alpha,comparison=condition,
                                 n_people=len(v),**estimates))
    return dict(participant_mean=people,summary=pd.DataFrame(summary),
                penalty_contrasts=pd.DataFrame(penalty_effects),pipeline_contrasts=pd.DataFrame(pipeline_effects),
                map_summary=pd.DataFrame(map_rows))


def write_outputs(scored, hashes, archived, output):
    frame, checks = verify(scored,archived)
    output.mkdir(parents=True,exist_ok=True)
    tables = summarize(frame)
    for name,df in dict(participant_map=frame,**tables).items():
        df.to_csv(output / (name+".csv"),index=False)
    checks.update(reference_graph_hashes_nki=hashes, bootstrap_draws=DRAWS, bootstrap_seed=SEED,
                  fixed_relative_penalties=list(FIXED), coral_shrinkage=GAMMA, calibration_states=CALIBRATION_N)
    (output/"validation.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"data/nki/inputs.h5")
    parser.add_argument("--reference",type=Path,default=ROOT/"data/nki/nki_reference.npz")
    parser.add_argument("--output",type=Path,default=ROOT/"results/matched-penalty-diagnostic")
    args = parser.parse_args()
    archived = selected_reference()
    rows, hashes = fixed_scores(args.source,args.reference,archived)
    write_outputs(rows,hashes,archived,args.output)


if __name__ == "__main__":
    main()
