"""Partition frozen prediction error by the observed means, variances and covariances."""
import argparse
import json
from pathlib import Path

from matched_penalty_diagnostic import (
    CALIBRATION_N, CALIBRATION_ROLE, DRAWS, FIXED, GAMMA, MAP_KEYS, ROOT, SEED,
    covariance_spectrum, fresh_test, matched_matrices, moment_map, pilot,
    read_graphs, regularized_power, weights,
)
import numpy as np
import pandas as pd

CASE = ["dataset", "target_id", "map_key", "alpha", "method"]
TERMS = [
    "lost_input_covariance", "prediction_variance_change", "squared_bias_change",
    "source_prediction_coupling", "mean_error_coupling", "source_error_term",
    "spatial_term", "total_loss", "source_r2", "repeat_r2",
]


def prediction_moments(y, s, t):
    """All columns are per delay. Moments use pooled held-out time points and divisor T."""
    my, ms, mt = (a.mean(axis=0) for a in (y, s, t))
    yc, sc, tc = y-my, s-ms, t-mt
    vy, vs, vt = ((a*a).mean(axis=0) for a in (yc, sc, tc))
    cys, cyt, cst = ((a*b).mean(axis=0) for a, b in ((yc,sc),(yc,tc),(sc,tc)))
    bs, bt = ms-my, mt-my
    # Keep the raw measured moments. Divide contributions by each delay's own target
    # variance before averaging them, exactly as for the original score.
    lost_cov = 2*(cys-cyt)/vy
    var_change = (vt-vs)/vy
    bias_change = (bt**2-bs**2)/vy
    coupling = 2*(cst-vs)/vy
    cross_bias = 2*bs*(mt-ms)/vy
    cross = 2*((s-y)*(t-s)).mean(axis=0)/vy
    spatial = ((t-s)**2).mean(axis=0)/vy
    rs = 1-((s-y)**2).mean(axis=0)/vy
    rt = 1-((t-y)**2).mean(axis=0)/vy
    return {
        "input_mean":my, "source_prediction_mean":ms, "repeat_prediction_mean":mt,
        "input_variance":vy, "source_prediction_variance":vs, "repeat_prediction_variance":vt,
        "input_source_covariance":cys, "input_repeat_covariance":cyt,
        "source_repeat_covariance":cst,
        "lost_input_covariance":lost_cov, "prediction_variance_change":var_change,
        "squared_bias_change":bias_change, "source_prediction_coupling":coupling,
        "mean_error_coupling":cross_bias, "source_error_term":cross,
        "spatial_term":spatial,"total_loss":rs-rt,"source_r2":rs,"repeat_r2":rt,
    }


def score_case(source, repeat, mapping, source_stream, target_stream):
    training = pilot.simulate(source, mapping, source_stream, 0, pilot.FIT_N)
    model = pilot.RidgeFamily.from_design(training)
    calibration, _ = pilot.simulate(repeat, mapping, target_stream, CALIBRATION_ROLE, CALIBRATION_N)
    mean_s, mean_t, scales, constant_s, constant_t = moment_map(training[0], calibration)
    xs, ys = fresh_test(source, mapping, target_stream)
    xt, yt = fresh_test(repeat, mapping, target_stream)
    np.testing.assert_array_equal(ys, yt)
    labels = ys[:, :len(pilot.DELAYS)]
    centered = xt-mean_t
    parcel = mean_s + centered*scales
    coral = np.broadcast_to(mean_s, xt.shape).copy()
    active = ~(constant_s | constant_t)
    if active.any():
        source_cov = covariance_spectrum((training[0]-mean_s)[:,active])
        target_cov = covariance_spectrum((calibration-mean_t)[:,active])
        transform = regularized_power(target_cov,GAMMA,-.5) @ regularized_power(source_cov,GAMMA,.5)
        coral[:,active] += centered[:,active] @ transform
    for alpha in FIXED:
        w = weights(model, alpha)
        s = (xs-model.mx) @ w + model.my
        for method, states in (("unaligned",xt),("parcel",parcel),("coral",coral)):
            t = (states-model.mx) @ w + model.my
            moments = prediction_moments(labels, s, t)
            for j, delay in enumerate(pilot.DELAYS):
                yield dict(alpha=alpha, method=method, delay=delay,
                           **{key:values[j] for key,values in moments.items()})


def calculate(nki_input, nki_reference):
    ids, nki, hashes = matched_matrices(nki_input, nki_reference)
    bnu, bnu_ids, _ = read_graphs("bnu1")
    settings = [("nki_"+name, ids, graphs) for name,graphs in nki.items()]
    settings.append(("beijing", bnu_ids, bnu))
    records = []
    for dataset, subjects, graphs in settings:
        pairs = [(pilot.reservoir(s,.9), pilot.reservoir(t,.9)) for s,t in zip(*graphs)]
        for map_key in MAP_KEYS:
            mapping = pilot.input_map(graphs.shape[-1], map_key)
            for i, (s,t) in enumerate(pairs):
                source_stream = 10000+i
                target_stream = source_stream+len(subjects)
                for row in score_case(s,t,mapping,source_stream,target_stream):
                    records.append(dict(dataset=dataset, target_id=str(subjects[i]), map_key=map_key,
                                        source_train_stream=source_stream, target_stream=target_stream, **row))
            print(dataset, "map", map_key, "complete", flush=True)
    return pd.DataFrame.from_records(records), hashes


def validate(frame, case_scores):
    if len(frame)!=64200 or frame.duplicated(CASE+["delay"]).any():
        raise ValueError("Unexpected number or identity of per-delay records")
    if not np.isfinite(frame.select_dtypes(include=np.number)).all().all():
        raise ValueError("Nonfinite prediction moment")
    errors = {
        "delay_loss_from_covariance_variance_bias": (
            frame.lost_input_covariance+frame.prediction_variance_change+frame.squared_bias_change-frame.total_loss),
        "delay_source_error_from_covariance_coupling_means": (
            frame.lost_input_covariance+frame.source_prediction_coupling+frame.mean_error_coupling-frame.source_error_term),
        "delay_loss_from_spatial_and_source_error": frame.spatial_term+frame.source_error_term-frame.total_loss,
    }
    ref = pd.read_csv(ROOT/"results/matched-penalty-diagnostic/participant_map.csv",dtype={"target_id":str})
    paired = case_scores.merge(ref,on=CASE,validate="one_to_one",suffixes=("","_archive"))
    assert len(paired)==len(ref)==len(case_scores)==6420
    for name, old in (("source_r2","source_r2_archive"),("repeat_r2","repeat_r2_archive"),
                      ("source_error_term","cross"),("total_loss","total")):
        errors["archive_"+name]=paired[name]-paired[old]
    errors["archive_spatial"]=paired.spatial_term-paired[["overall","regional","joint"]].sum(axis=1)
    maxima={key:float(value.abs().max()) for key,value in errors.items()}
    if max(maxima.values())>1e-10:
        raise AssertionError(maxima)
    return maxima


def summarize(people):
    rows=[]
    for (dataset,alpha),block in people.groupby(["dataset","alpha"]):
        groups={method:sub.set_index("target_id")[TERMS].sort_index() for method,sub in block.groupby("method")}
        pd.testing.assert_index_equal(groups["parcel"].index,groups["coral"].index)
        groups["coral_minus_parcel"]=groups["coral"]-groups["parcel"]
        n=len(groups["parcel"])
        draws=np.random.default_rng(SEED).integers(n,size=(DRAWS,n))
        for comparison, values in groups.items():
            point=values.mean()
            boot=values.to_numpy()[draws].mean(axis=1)
            lower,upper=np.quantile(boot,[.025,.975],axis=0)
            for j, metric in enumerate(TERMS):
                rows.append(dict(dataset=dataset,alpha=alpha,comparison=comparison,metric=metric,
                                 n_people=n,mean=point[metric],lower=lower[j],upper=upper[j]))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"data/nki/inputs.h5")
    p.add_argument("--reference",type=Path,default=ROOT/"data/nki/nki_reference.npz")
    p.add_argument("--output",type=Path,default=ROOT/"results/prediction-moments")
    args=p.parse_args()
    frame,hashes=calculate(args.source,args.reference)
    measures=frame.columns.drop([*CASE,"delay","source_train_stream","target_stream"]).tolist()
    cases=frame.groupby(CASE,as_index=False)[measures].mean()
    checks=validate(frame,cases)
    people=cases.groupby(["dataset","target_id","alpha","method"],as_index=False)[TERMS].mean()
    args.output.mkdir(exist_ok=True,parents=True)
    summary=summarize(people)
    summary.to_csv(args.output/"summary.csv",index=False)
    for name,table in (("participant_map_delay",frame),("participant_map",cases)):
        table.to_csv(args.output/(name+".csv.gz"),index=False,
                     compression={"method":"gzip","compresslevel":5,"mtime":0})
    people.to_csv(args.output/"participant_mean.csv",index=False)
    verification=dict(per_delay_records=len(frame),participant_map_method_penalty_records=len(cases),
                      max_absolute_r2_discrepancies=checks,reference_graph_hashes_nki=hashes,
                      bootstrap_seed=SEED,participant_bootstrap_draws=DRAWS)
    (args.output/"validation.json").write_text(json.dumps(verification,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
