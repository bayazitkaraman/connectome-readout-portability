"""Test frozen luminance readouts across Allen Visual Coding imaging sessions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
METHODS = ("unaligned", "parcel", "coral")
ALPHAS = np.array([0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
GAMMA = 0.01
LAG = 6
DRAWS = 10_000
SEED = 20261203
WITHIN_TERMS = ("overall", "regional", "joint", "source_error", "spatial",
                "covariance_loss", "variance_change", "bias_change")
SCORE_METRICS = (
    "source_r2", "repeat_r2", "total_loss", "overall", "regional", "joint",
    "source_error", "spatial", "covariance_loss", "variance_change", "bias_change",
    "source_input_cov", "repeat_input_cov", "source_pred_var", "repeat_pred_var",
    "within_source_first_r2", "within_source_later_r2", "within_source_loss",
    *(f"within_source_{term}" for term in WITHIN_TERMS),
)


def fit_and_align(training, calibration, y_train, baseline):
    ridge_family, moment_map, covariance_spectrum, regularized_power = baseline
    model = ridge_family.from_design((training, y_train[:, None]))
    if not np.isfinite(model.scale) or model.scale <= 0:
        raise ValueError("The source training states have no variance.")
    slopes = np.column_stack([model.weights(alpha)[:, 0] for alpha in ALPHAS])
    ms, mt, scale, silent_s, silent_t = moment_map(training, calibration)
    active = ~(silent_s | silent_t)
    if not active.any():
        raise ValueError("The matched source and target cells have no common varying cells.")
    cov_s = covariance_spectrum((training-ms)[:, active])
    cov_t = covariance_spectrum((calibration-mt)[:, active])
    transform = regularized_power(cov_t, GAMMA, -0.5) @ regularized_power(cov_s, GAMMA, 0.5)

    def align(x, method):
        if method == "unaligned":
            return x
        if method == "parcel":
            return ms + (x-mt)*scale
        result = np.broadcast_to(ms, x.shape).copy()
        result[..., active] += (x[..., active] - mt[active]) @ transform
        return result

    bias = float(model.my[0]) - model.mx @ slopes
    return slopes, bias, align, active


def r2(prediction, y):
    return 1 - np.mean((prediction-y[None, :, None])**2, axis=(0, 1))/np.var(y)


def comparison(xs, xt, y, slopes, ps, pt):
    """Compute the diagnostic over every crossed pairing of trials at matched movie frames."""
    vy = np.var(y)
    state_power = (np.mean(xs**2, axis=(0, 1)) + np.mean(xt**2, axis=(0, 1))
                   - 2*np.mean(xs.mean(axis=0)*xt.mean(axis=0), axis=0))
    overall = state_power.mean() * (slopes**2).sum(axis=0) / vy
    regional = state_power @ (slopes**2) / vy
    source_r2, repeat_r2 = r2(ps, y), r2(pt, y)
    e = ps - y[None, :, None]
    # Movie gray level has a large common offset compared with its frame-to-frame variance.
    # Removing it from both predictions avoids cancellation without changing their difference.
    psc, ptc = ps-y.mean(), pt-y.mean()
    spatial = (np.mean(ptc**2, axis=(0, 1)) + np.mean(psc**2, axis=(0, 1))
               - 2*np.mean(psc.mean(axis=0)*ptc.mean(axis=0), axis=0)) / vy
    cross = 2*(np.mean(e.mean(axis=0)*ptc.mean(axis=0), axis=0)-np.mean(e*psc, axis=(0, 1))) / vy
    loss = source_r2-repeat_r2
    ms, mt = ps.mean(axis=(0, 1)), pt.mean(axis=(0, 1))
    cs, ct = ps-ms, pt-mt
    source_var, repeat_var = np.mean(cs**2, axis=(0, 1))/vy, np.mean(ct**2, axis=(0, 1))/vy
    yc = (y-y.mean())[None, :, None]
    source_cov, repeat_cov = np.mean(cs*yc, axis=(0, 1))/vy, np.mean(ct*yc, axis=(0, 1))/vy
    cov_loss = 2*(source_cov-repeat_cov)
    var_change = repeat_var-source_var
    bias_change = ((mt-y.mean())**2 - (ms-y.mean())**2) / vy
    np.testing.assert_allclose(spatial+cross, loss, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(cov_loss+var_change+bias_change, loss, rtol=1e-9, atol=1e-10)
    return dict(source_r2=source_r2, repeat_r2=repeat_r2, total_loss=loss, overall=overall,
                regional=regional-overall, joint=spatial-regional, source_error=cross, spatial=spatial,
                covariance_loss=cov_loss, variance_change=var_change, bias_change=bias_change,
                source_input_cov=source_cov, repeat_input_cov=repeat_cov, source_pred_var=source_var,
                repeat_pred_var=repeat_var)


def explicit_pair_check(xs, xt, y, w, ps, pt, terms, a):
    """Cross-check the factorized implementation by directly averaging every trial pair."""
    power = np.zeros(xs.shape[-1])
    proj = cross = 0.
    for i, s in enumerate(xs):
        for j, t in enumerate(xt):
            delta = t-s
            change = delta @ w
            np.testing.assert_allclose(change, pt[j, :, a]-ps[i, :, a], rtol=1e-8, atol=1e-9)
            power += np.mean(delta**2, axis=0)
            proj += np.mean(change**2)
            cross += 2*np.mean((ps[i, :, a]-y)*change)
    scale = len(xs)*len(xt)*np.var(y)
    iso = power.mean()*np.sum(w**2)
    diagonal = power @ (w**2)
    check = np.array([iso, diagonal-iso, proj-diagonal, cross])/scale
    observed = [terms[k][a] for k in ("overall", "regional", "joint", "source_error")]
    np.testing.assert_allclose(check, observed, rtol=1e-9, atol=1e-10)
    return float(np.max(np.abs(check-observed)))


def phase_scores(predictions, y):
    """Vector of held-out R² for every circular shift of the common scored luminance sequence."""
    yc = y - y.mean()
    pc = predictions - y.mean()
    vy = np.var(y)
    cross = np.fft.irfft(np.fft.rfft(pc.mean(axis=0), axis=0)
                         * np.conj(np.fft.rfft(yc))[:, None], n=len(y), axis=0) / len(y)
    scores = (2*cross - np.mean(pc**2, axis=(0,1))) / vy
    np.testing.assert_allclose(scores[0], r2(predictions, y), atol=1e-10)
    np.testing.assert_allclose(scores[90], r2(predictions, np.roll(y, 90)), atol=1e-10)
    return scores


def score_mouse(file, baseline):
    with np.load(file, allow_pickle=False) as data:
        source = data["source"].astype(float)
        repeat = data["repeat"].astype(float)
        luminance = data["luminance"].astype(float)
        cell_ids = data["cell_ids"]
        meta = {k: str(data[k].item()) for k in
                ("mouse_id", "source_session_id", "repeat_session_id", "source_date", "repeat_date",
                 "source_type", "repeat_type")}
        np.testing.assert_array_equal(data["frame_ids"], np.arange(900))
    if (source.shape != repeat.shape or source.shape[:2] != (10, 900)
            or len(set(cell_ids)) != source.shape[-1] or len(cell_ids) < 10 or luminance.shape != (900,)):
        raise ValueError(f"Unexpected pair layout in {file.name}: {source.shape}, {repeat.shape}")
    if not all(np.isfinite(x).all() for x in (source, repeat, luminance)) or np.var(luminance) == 0:
        raise ValueError(f"Some measured states or stimulus frames are invalid in {file.name}")
    assert meta["source_date"] < meta["repeat_date"] and meta["source_session_id"] != meta["repeat_session_id"]
    xs, xt = source[:, LAG:], repeat[:, LAG:]
    y = luminance[:-LAG]
    train = xs[:4].reshape(-1, len(cell_ids))
    cal = xt[:4].reshape(-1, len(cell_ids))
    slopes, intercept, align, active = fit_and_align(train, cal, np.tile(y, 4), baseline)
    ss = xs[6:]
    ps = ss @ slopes + intercept
    within = comparison(ss[:2], ss[2:], y, slopes, ps[:2], ps[2:])
    within_check_error = max(explicit_pair_check(ss[:2], ss[2:], y, slopes[:,a],
                                                 ps[:2], ps[2:], within, a)
                             for a in range(len(ALPHAS)))
    rows, shifts = [], []
    largest_check_error = 0.
    for method in METHODS:
        val = align(xt[4:6], method) @ slopes + intercept
        val_mse = np.mean((val - y[None,:,None])**2, axis=(0,1))
        stm = align(xt[6:], method)
        pt = stm @ slopes + intercept
        metrics = comparison(ss, stm, y, slopes, ps, pt)
        for a in (2, 4, 5):  # all fixed settings displayed in the recorded-data figure
            error = explicit_pair_check(ss, stm, y, slopes[:,a], ps, pt, metrics, a)
            largest_check_error = max(largest_check_error, error)
        metrics.update(within_source_first_r2=within["source_r2"], within_source_later_r2=within["repeat_r2"],
                       within_source_loss=within["total_loss"])
        metrics.update({f"within_source_{term}": within[term] for term in WITHIN_TERMS})
        shifts.append(phase_scores(pt, y))
        for a, alpha in enumerate(ALPHAS):
            rows.append(dict(**meta, n_cells=len(cell_ids), n_active=int(active.sum()), test_rows=4*len(y),
                             method=method, alpha=alpha, validation_mse=val_mse[a],
                             **{name: metrics[name][a] for name in SCORE_METRICS}))
    checks = dict(mouse_id=meta["mouse_id"], pair_file=file.name, file_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                  luminance_sha256=hashlib.sha256(luminance.tobytes()).hexdigest(), cells=len(cell_ids),
                  n_frames=len(y), explicit_pair_check_error=largest_check_error,
                  within_explicit_pair_check_error=within_check_error)
    return rows, np.stack(shifts, axis=0), checks


def choose(validation, counts):
    n, methods, penalties = validation.shape
    totals = (counts @ validation.reshape(n,-1)).reshape(len(counts), methods, penalties)
    scores = totals[:,None] - counts[:,:,None,None] * validation[None]
    return scores.argmin(axis=-1)


def summarize(frame, shift_curves, draws, output):
    mice = sorted(frame.mouse_id.unique())
    n = len(mice)
    idx = pd.MultiIndex.from_product([mice, METHODS, ALPHAS], names=["mouse_id", "method", "alpha"])
    arranged = frame.set_index(idx.names).reindex(idx)
    values = arranged[list(SCORE_METRICS)].to_numpy().reshape(n,3,6,-1)
    validation = arranged.validation_mse.to_numpy().reshape(n,3,6)
    assert np.isfinite(values).all() and np.isfinite(validation).all()
    mouse = np.arange(n)[:,None]
    meth = np.arange(3)[None,:]
    choices = choose(validation, np.ones((1,n), dtype=int))[0]
    for i in range(n):
        np.testing.assert_array_equal(choices[i], validation[np.arange(n)!=i].mean(axis=0).argmin(axis=-1))
    selection_idx = [(mice[i], METHODS[j], ALPHAS[choices[i,j]]) for i in range(n) for j in range(3)]
    selected_rows = arranged.loc[selection_idx].reset_index()
    selected_rows.to_csv(output/"mouse_selected.csv", index=False)

    rng = np.random.default_rng(SEED)
    sample = rng.integers(n, size=(draws,n))
    counts = np.zeros((draws,n),dtype=int)
    np.add.at(counts, (np.arange(draws)[:,None],sample), 1)
    if np.any(counts.max(axis=1)==n):
        raise ValueError("A bootstrap draw has no distinct validation donor")
    chosen = values[mouse,meth,choices]
    boot = []
    for start in range(0, draws, 100):
        batch = counts[start:start+100]
        sel = choose(validation, batch)
        outcome = values[mouse,meth,sel]
        boot.append(np.einsum("bn,bnmq->bmq", batch, outcome)/n)
    boot = np.concatenate(boot)
    selected_means = chosen.mean(axis=0)
    rows = []
    gain_counts = []
    trial_reference = []
    def emit(mode, method, alpha, point, dist):
        lo, hi = np.quantile(dist,[.025,.975],axis=0)
        for k, metric in enumerate(SCORE_METRICS):
            rows.append(dict(mode=mode, method=method, alpha=alpha, metric=metric,
                             mean=point[k], lower=lo[k], upper=hi[k], n_mice=n))
    def comparisons(mode, alpha, means, samples):
        for j, method in enumerate(METHODS):
            emit(mode,method,alpha,means[j],samples[:,j])
        for j,k in [(1,0),(2,0),(2,1)]:
            emit(mode,f"{METHODS[j]}_minus_{METHODS[k]}",alpha,means[j]-means[k],
                 samples[:,j]-samples[:,k])
    comparisons("selected",np.nan,selected_means,boot)
    for a, alpha in enumerate(ALPHAS):
        bv = (counts @ values[:,:,a].reshape(n,-1) / n).reshape(draws,3,-1)
        comparisons("fixed",alpha,values[:,:,a].mean(axis=0),bv)
        for j,k in [(1,0),(2,0),(2,1)]:
            delta = values[:,j,a,1] - values[:,k,a,1]
            direct = delta[sample].mean(axis=1)
            np.testing.assert_allclose(direct, bv[:,j,1]-bv[:,k,1], atol=1e-12)
            gain_counts.append(dict(alpha=alpha, method=METHODS[j], reference=METHODS[k],
                                    n_gain=int((delta>0).sum()), n_loss=int((delta<0).sum()),
                                    n_tie=int((delta==0).sum()), mean_r2_difference=delta.mean(),
                                    lower=np.quantile(direct,.025), upper=np.quantile(direct,.975)))
        for term in ("overall", "regional", "joint", "source_error", "spatial", "total_loss"):
            across = values[:,0,a,SCORE_METRICS.index(term)]
            label = "loss" if term=="total_loss" else term
            within = values[:,0,a,SCORE_METRICS.index(f"within_source_{label}")]
            for condition,x in (("within_source",within),("across_unaligned",across),
                                ("across_minus_within",across-within)):
                ci = np.quantile(x[sample].mean(axis=1),[.025,.975])
                trial_reference.append(dict(alpha=alpha, term=term, comparison=condition,
                                            mean=x.mean(), lower=ci[0], upper=ci[1], n_mice=n))
    pd.DataFrame(gain_counts).to_csv(output/"fixed_gain_counts.csv", index=False)
    pd.DataFrame(trial_reference).to_csv(output/"trial_reference.csv", index=False)
    estimates = pd.DataFrame(rows)
    estimates.to_csv(output/"estimates.csv", index=False)

    # Each curve is averaged at the same movie time shift across mice after donor-only tuning.
    phase_result, phase_frame = [], []
    for j, method in enumerate(METHODS):
        result = np.mean([shift_curves[ident][j,:,choices[i,j]] for i,ident in enumerate(mice)],axis=0)
        np.testing.assert_allclose(result[0], selected_means[j,SCORE_METRICS.index("repeat_r2")], atol=1e-10)
        offsets = np.arange(90, len(result)-90+1)
        phase_result.append(dict(method=method, matched=result[0], n_offsets=len(offsets),
                                 median_shifted=np.median(result[offsets]),
                                 upper95_shifted=np.quantile(result[offsets], .95),
                                 max_shifted=np.max(result[offsets])))
        phase_frame.extend(dict(method=method,shift_frames=int(f),repeat_r2=result[f])
                           for f in [0,*offsets])
    pd.DataFrame(phase_result).to_csv(output/"phase_reference.csv",index=False)
    pd.DataFrame(phase_frame).to_csv(output/"phase_offsets.csv",index=False)
    # Reconstruct the primary bootstrap effect one mouse at a time with explicit donor exclusion.
    check = np.zeros(draws)
    for i in range(n):
        donor_counts = counts.copy()
        donor_counts[:,i] = 0
        val = (donor_counts @ validation.reshape(n,-1)).reshape(draws,3,6)
        a_parcel, a_coral = val[:,1].argmin(axis=1), val[:,2].argmin(axis=1)
        check += counts[:,i]*(values[i,2,a_coral,1]-values[i,1,a_parcel,1])/n
    np.testing.assert_allclose(check, boot[:,2,1]-boot[:,1,1], atol=1e-10)
    return selected_rows, estimates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=HERE.parents[3])
    parser.add_argument("--pairs",type=Path,default=HERE/"data-work"/"pairs")
    parser.add_argument("--output",type=Path,default=HERE/"results")
    args = parser.parse_args()
    sys.path[:0] = [str(args.project.resolve()),str(args.project.resolve()/"scripts")]
    from run_feasibility import RidgeFamily
    from coral_ten_maps import covariance_spectrum, regularized_power
    from unlabeled_parcel_alignment import moment_map
    baseline = RidgeFamily, moment_map, covariance_spectrum, regularized_power
    files = sorted(args.pairs.glob("*.npz"))
    if len(files) != 20:
        raise ValueError(f"Expected all 20 eligible independent mice; found {len(files)} files")
    args.output.mkdir(exist_ok=True,parents=True)
    rows, shifts, checks = [], {}, []
    for file in files:
        obs, curves, qc = score_mouse(file, baseline)
        if qc["mouse_id"] in shifts:
            raise ValueError("Repeated mouse across containers")
        rows.extend(obs)
        shifts[qc["mouse_id"]] = curves
        checks.append(qc)
        print("Scored", qc["mouse_id"], qc["cells"], flush=True)
    assert len({q["luminance_sha256"] for q in checks}) == 1
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output/"mouse_fixed.csv",index=False)
    selection, estimates = summarize(frame, shifts, DRAWS, args.output)
    selection.groupby(["method","alpha"]).size().rename("n_mice").to_csv(args.output/"selection_counts.csv")
    obs = selection.pivot(index="mouse_id",columns="method",values="repeat_r2")
    delta = obs.coral-obs.parcel
    pairs = frame.drop_duplicates("mouse_id")
    days = (pd.to_datetime(pairs.repeat_date,utc=True)-pd.to_datetime(pairs.source_date,utc=True)).dt.total_seconds()/86400
    verification = dict(
        mice=len(files), candidates=ALPHAS.tolist(), gamma=GAMMA, lag=LAG, bootstrap_draws=DRAWS,
        bootstrap_seed=SEED, actual_source_protocols=pairs.source_type.value_counts().to_dict(),
        matched_cells_range=[int(pairs.n_cells.min()),int(pairs.n_cells.max())],
        matched_cells_median=float(pairs.n_cells.median()), days_range=[float(days.min()),float(days.max())],
        days_median=float(days.median()),
        max_four_term_error=float(np.max(np.abs(frame.total_loss-frame[["overall","regional","joint","source_error"]].sum(axis=1)))),
        max_moment_error=float(np.max(np.abs(frame.total_loss-frame[["covariance_loss","variance_change","bias_change"]].sum(axis=1)))),
        max_within_four_term_error=float(np.max(np.abs(frame.within_source_loss-frame[
            ["within_source_"+name for name in ("overall","regional","joint","source_error")]].sum(axis=1)))),
        max_within_moment_error=float(np.max(np.abs(frame.within_source_loss-frame[
            ["within_source_"+name for name in ("covariance_loss","variance_change","bias_change")]].sum(axis=1)))),
        selected_coral_above_parcel=int((delta>0).sum()), source_hash_note="Processed pair SHA-256 values and stimulus checksum below.",
        mouse_files=checks,
    )
    (args.output/"verification.json").write_text(json.dumps(verification,indent=2)+"\n", encoding="utf-8")
    print(estimates.query("mode=='selected' and metric=='repeat_r2'").to_string(index=False))


if __name__ == "__main__":
    main()
