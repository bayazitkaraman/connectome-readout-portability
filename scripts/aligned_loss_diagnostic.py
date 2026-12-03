"""Recompute four signed contributions before and after unlabeled alignment on both native cohorts."""
import argparse
import json
from pathlib import Path

# Import the study numerical environment before NumPy initializes its thread pools.
from coral_ten_maps import (
    CALIBRATION_N, CALIBRATION_ROLE, MAP_KEYS, covariance_spectrum, fresh_test, moment_map,
    pilot, read_graphs, regularized_power, r_squared, transfer, weights,
)
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/aligned-loss-diagnostic"
KEY = ["cohort", "target_id", "map_key"]
TERMS = ["overall", "regional", "joint", "cross"]
ESTIMATES = TERMS + ["total"]
METHODS = ["unaligned", "parcel", "coral"]
SEED = 20261129
N_BOOT = 10_000
GAMMA = .01


def signed_terms(source_test, target_test, labels, slopes, source_error):
    """Return mean contributions in held-out R² units, averaging delays after normalization."""
    delta = target_test - source_test
    dw = delta @ slopes
    marginal_power = np.mean(delta**2, axis=0)
    variance = labels.var(axis=0)
    isotropic = np.mean(marginal_power.mean() * np.sum(slopes**2, axis=0) / variance)
    diagonal = np.mean((marginal_power @ (slopes**2)) / variance)
    projection = np.mean(np.mean(dw**2, axis=0) / variance)
    cross = np.mean(2 * np.mean(source_error * dw, axis=0) / variance)
    return dict(overall=isotropic, regional=diagonal-isotropic, joint=projection-diagonal, cross=cross)


def score_pair(source_net, target_net, mapping, source_stream, target_stream, alpha):
    training = pilot.simulate(source_net, mapping, source_stream, 0, pilot.FIT_N)
    model = pilot.RidgeFamily.from_design(training)
    slopes = weights(model, alpha)
    calibration = pilot.simulate(target_net, mapping, target_stream, CALIBRATION_ROLE, CALIBRATION_N)[0]
    mu_s, mu_t, scale, silent_s, silent_t = moment_map(training[0], calibration)
    active = ~(silent_s | silent_t)
    if active.any():
        cs = covariance_spectrum((training[0] - mu_s)[:, active])
        ct = covariance_spectrum((calibration - mu_t)[:, active])
        coral_map = regularized_power(ct, GAMMA, -.5) @ regularized_power(cs, GAMMA, .5)

    # Calibration is complete. All conditions now receive identical held-out signals.
    xs, ys = fresh_test(source_net, mapping, target_stream)
    xt, yt = fresh_test(target_net, mapping, target_stream)
    np.testing.assert_array_equal(ys, yt)
    labels = ys[:, :len(pilot.DELAYS)]
    source_prediction = (xs - model.mx) @ slopes + model.my
    source_error = source_prediction - labels
    source_score = r_squared(labels, source_prediction)
    centered = xt - mu_t
    parcel = mu_s + centered * scale
    coral = np.broadcast_to(mu_s, xt.shape).copy()
    if active.any():
        coral[:, active] += centered[:, active] @ coral_map
    rows = []
    for method, states in zip(METHODS, (xt, parcel, coral)):
        repeat_score = r_squared(labels, (states-model.mx) @ slopes + model.my)
        parts = signed_terms(xs, states, labels, slopes, source_error)
        loss = source_score - repeat_score
        np.testing.assert_allclose(sum(parts.values()), loss, rtol=2e-11, atol=2e-12)
        rows.append(dict(method=method, source_r2=source_score, repeat_r2=repeat_score, total=loss,
                         **parts, constant_source_parcels=int(silent_s.sum()),
                         constant_target_parcels=int(silent_t.sum())))
    return rows


def native_scores():
    archive = pd.read_csv(ROOT/"results/coral-ten-maps/participant_map.csv", dtype={"target_id": str})
    archive = archive.loc[archive.shrinkage == GAMMA].set_index(KEY, verify_integrity=True)
    records, wire = [], []
    for cohort in ("nki", "bnu1"):
        scans, ids, half = read_graphs(cohort)
        triangle = np.triu_indices(scans.shape[-1], 1)
        networks = [(pilot.reservoir(first, transfer.GAIN), pilot.reservoir(second, transfer.GAIN))
                    for first, second in zip(*scans)]
        for target_id, first, second in zip(ids, *scans):
            wire.append(dict(cohort=cohort, target_id=str(target_id),
                             edge_r=np.corrcoef(first[triangle], second[triangle])[0, 1]))
        for map_key in MAP_KEYS:
            mapping = pilot.input_map(scans.shape[-1], map_key)
            for idx, (person, (source, repeat)) in enumerate(zip(ids, networks)):
                target_id = str(person)
                ref = archive.loc[cohort, target_id, map_key]
                source_stream, target_stream = 10000 + idx, 10000 + idx + len(ids)
                assert ref.source_train_stream == source_stream and ref.target_stream == target_stream
                scores = score_pair(source, repeat, mapping, source_stream, target_stream, ref.alpha)
                for scored in scores:
                    records.append(dict(cohort=cohort, target_id=target_id, map_key=map_key,
                                        scan_half=half, alpha=ref.alpha, source_train_stream=source_stream,
                                        target_stream=target_stream, **scored))
            print(f"Completed {cohort} map {map_key}", flush=True)
    frame = pd.DataFrame(records)
    frame.set_index(KEY + ["method"], verify_integrity=True)
    assert len(frame) == 820 * 3
    assert frame.groupby(["cohort", "target_id", "method"]).size().eq(10).all()
    errors = {}
    for method, expected in zip(METHODS, ("untouched_r2", "parcel_r2", "coral_r2")):
        f = frame.loc[frame.method == method].set_index(KEY).sort_index()
        a = archive.sort_index()
        pd.testing.assert_index_equal(f.index, a.index)
        errors[method + "_source_r2"] = float((f.source_r2 - a.source_r2).abs().max())
        errors[method + "_repeat_r2"] = float((f.repeat_r2 - a[expected]).abs().max())
    ref_loss = pd.read_csv(ROOT/"results/regional-noise/participant_map.csv", dtype={"target_id": str})
    ref_loss = ref_loss.set_index(KEY, verify_integrity=True).sort_index()
    untouched = frame[frame.method == "unaligned"].set_index(KEY).sort_index()
    pd.testing.assert_index_equal(untouched.index, ref_loss.index)
    for part, reference in zip(TERMS, ("isotropic_loss", "diagonal_minus_isotropic",
                                      "spatial_minus_diagonal", "repeat_minus_spatial")):
        errors["unaligned_" + part] = float((untouched[part]-ref_loss[reference]).abs().max())
    counts = pd.read_csv(ROOT/"results/alignment-ten-maps/participant_map.csv", dtype={"target_id":str})
    counts = counts.set_index(KEY, verify_integrity=True).sort_index()
    for col in ("constant_source_parcels", "constant_target_parcels"):
        pd.testing.assert_series_equal(untouched[col], counts[col])
    errors["closure"] = float((frame[TERMS].sum(axis=1)-frame.total).abs().max())
    assert max(errors.values()) < 1e-10
    return frame, pd.DataFrame(wire), errors


def summarize(values, cohort, comparison, shares=False):
    """Paired resampling unit is one participant, whose ten maps have already been averaged."""
    v = values[ESTIMATES].sort_index().to_numpy()
    draws = np.random.default_rng(SEED).integers(len(v), size=(N_BOOT, len(v)))
    bootstrap = v[draws].mean(axis=1)
    point = v.mean(axis=0)
    bounds = np.quantile(bootstrap, [.025,.975], axis=0)
    np.testing.assert_allclose(v[:,:4].sum(axis=1),v[:,4],atol=2e-12)
    if shares:
        ratios = 100 * point / point[-1]
        ratio_bounds = np.quantile(100*bootstrap/bootstrap[:,[-1]], [.025,.975], axis=0)
    rows = []
    for i, label in enumerate(ESTIMATES):
        rows.append(dict(cohort=cohort, comparison=comparison, term=label, mean=point[i],
                         lower=bounds[0,i], upper=bounds[1,i], n_negative_people=int((v[:,i]<0).sum()),
                         n_people=len(v), share_of_loss_pct=ratios[i] if shares else np.nan,
                         share_low=ratio_bounds[0,i] if shares else np.nan,
                         share_high=ratio_bounds[1,i] if shares else np.nan))
    return rows


def wiring_check(people):
    x, y = people.edge_r.to_numpy(), people["total"].to_numpy()
    idx = np.random.default_rng(SEED).integers(len(x), size=(N_BOOT,len(x)))
    # Resampling participants yields repeated values; rank each draw independently.
    rx, ry = rankdata(x[idx],axis=1), rankdata(y[idx],axis=1)
    rx, ry = rx-rx.mean(axis=1,keepdims=True), ry-ry.mean(axis=1,keepdims=True)
    rho = np.sum(rx*ry,axis=1)/np.sqrt(np.sum(rx**2,axis=1)*np.sum(ry**2,axis=1))
    lo, hi = np.quantile(rho,[.025,.975])
    return dict(n_people=len(people),spearman=spearmanr(x,y).statistic,lower=lo,upper=hi)


def describe(frame, wiring):
    base = frame.loc[frame.method == "unaligned"].copy()
    base["max_visit_count"] = base[["constant_source_parcels","constant_target_parcels"]].max(axis=1)
    people = base.groupby(["cohort","target_id"],as_index=False)[
        [*ESTIMATES,"constant_source_parcels","constant_target_parcels","max_visit_count"]].mean()
    people = people.merge(wiring, on=["cohort","target_id"],validate="one_to_one")
    people["low_constant"] = people.max_visit_count <= 2
    silent, rank, subgroup = [], [], []
    for cohort, data in base.groupby("cohort"):
        p = people[people.cohort == cohort].sort_values("target_id")
        for field in ("constant_source_parcels","constant_target_parcels","max_visit_count"):
            col = data[field]
            silent.append(dict(cohort=cohort,measure=field,participant_maps=len(col),n_people=len(p),
                               mean=col.mean(),minimum=int(col.min()),maximum=int(col.max()),
                               n_at_least_15=int((col>=15).sum())))
        rank.append(dict(cohort=cohort,**wiring_check(p)))
        subgroup += summarize(p[p.low_constant].set_index("target_id"),cohort,"low_constant",True)
    return people, pd.DataFrame(silent), pd.DataFrame(rank), pd.DataFrame(subgroup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    frame,wiring,errors=native_scores()
    means=frame.groupby(["cohort","target_id","method"],as_index=False)[
        ["source_r2","repeat_r2",*ESTIMATES]].mean()
    summary=[]
    for cohort, block in means.groupby("cohort"):
        values={k:part.set_index("target_id").sort_index() for k,part in block.groupby("method")}
        for k in METHODS:
            summary.extend(summarize(values[k],cohort,k,True))
        for a,b in [("unaligned","parcel"),("unaligned","coral"),("coral","parcel")]:
            contrast=values[a][ESTIMATES]-values[b][ESTIMATES]
            np.testing.assert_allclose(contrast.total,values[b].repeat_r2-values[a].repeat_r2,atol=2e-12)
            summary.extend(summarize(contrast,cohort,a+"_minus_"+b))
    people,silent,ranks,sub=describe(frame,wiring)
    for name,df in [("participant_map",frame),("participant_mean",means),("summary",pd.DataFrame(summary)),
                    ("constant_counts",silent),("wiring_summary",ranks),("wiring_people",people),
                    ("subgroup_summary",sub)]:
        df.to_csv(out/(name+".csv"),index=False)
    record=dict(native_pairs=820,method_rows=len(frame),participants=82,calibration_rows=CALIBRATION_N,
                coral_shrinkage=GAMMA,bootstrap_draws=N_BOOT,bootstrap_seed=SEED,
                maximum_absolute_error=errors)
    (out/"validation.json").write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()

