"""Compare individual repeat-scan R² estimates with a held-out same-map cohort mean."""
import argparse
import os
from pathlib import Path

for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from headline_robustness import evaluate_pair, fresh_test, pilot, read_graphs


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "individual-score-comparators"
KEY = ["cohort", "map_key", "target_id", "alpha"]
METHODS = ["cohort_mean", "isotropic", "regional", "spatial"]
BOOT_SEED = 20261129
N_BOOT = 10_000


def native_rows(frame):
    return frame.loc[frame.setting.str.fullmatch(r"map_1[0-9]") &
                     frame.representation.eq("native") & frame.radius.eq(0.9)].copy()


def input_tables():
    regional = pd.read_csv(RESULTS / "regional-noise/participant_map.csv", dtype={"target_id": str})
    headline = native_rows(pd.read_csv(RESULTS / "headline-robustness/people.csv", dtype={"target_id": str}))
    validation = native_rows(pd.read_csv(RESULTS / "headline-robustness/validation.csv.gz",
                                         dtype={"target_id": str}))
    selected = headline.loc[headline.rule.eq("retuned"), KEY + ["repeat_r2", "noise_r2"]]
    frame = regional.merge(selected, on=KEY, how="outer", validate="one_to_one")
    assert len(frame) == 820 and not frame.isna().any().any()
    assert frame.groupby("cohort").target_id.nunique().to_dict() == {"nki": 25, "bnu1": 57}
    assert frame.groupby(["cohort", "target_id"]).map_key.nunique().eq(10).all()
    np.testing.assert_allclose(frame.repeat_r2, frame.source_r2 - frame.repeat_loss, atol=5e-11, rtol=0)
    np.testing.assert_allclose(frame.noise_r2, frame.source_r2 - frame.isotropic_loss, atol=5e-11, rtol=0)
    frame["isotropic_r2"] = frame.noise_r2
    frame["regional_r2"] = frame.diagonal_r2
    frame["spatial_r2"] = frame.source_r2 - frame.spatial_loss
    for (cohort, key), group in frame.groupby(["cohort", "map_key"]):
        rows = validation.loc[validation.cohort.eq(cohort) & validation.map_key.eq(key)]
        mse = rows.pivot(index="target_id", columns="alpha", values="validation_mse")
        assert set(group.target_id) == set(mse.index) and not mse.isna().any().any()
        for row in group.itertuples():
            assert row.alpha == mse.drop(index=row.target_id).mean().idxmin()
    # Multiple scoring rules sometimes evaluated the same participant, map and penalty.
    archived = headline.groupby(KEY).repeat_r2
    np.testing.assert_allclose(archived.min(), archived.max(), rtol=0, atol=1e-12)
    return frame, archived.first().to_dict()


def complete_donor_scores(frame, scores, use_archive):
    needed = set()
    for (cohort, key), group in frame.groupby(["cohort", "map_key"]):
        for alpha in group.alpha.unique():
            needed.update((cohort, key, person, alpha) for person in group.target_id)
    missing = sorted(needed - scores.keys())
    if use_archive:
        extra = pd.read_csv(OUT / "additional_donor_scores.csv", dtype={"target_id": str},
                            float_precision="round_trip")
    else:
        records = []
        for cohort, key, person, alpha in missing:
            graphs, ids, _ = read_graphs(cohort)
            i = list(map(str, ids)).index(person)
            mapping = pilot.input_map(graphs.shape[-1], key)
            source = pilot.reservoir(graphs[0, i], 0.9)
            target = pilot.reservoir(graphs[1, i], 0.9)
            stream = 10000 + i
            model = pilot.RidgeFamily.from_design(pilot.simulate(source, mapping, stream, 0, pilot.FIT_N))
            xs, ys = fresh_test(source, mapping, stream + len(ids))
            xt, yt = fresh_test(target, mapping, stream + len(ids))
            np.testing.assert_array_equal(ys, yt)
            labels = ys[:, :len(pilot.DELAYS)]
            selected = frame.loc[frame.cohort.eq(cohort) & frame.map_key.eq(key) &
                                 frame.target_id.eq(person), "alpha"].item()
            original = evaluate_pair(model, xs, xt, labels, selected)["repeat_r2"]
            np.testing.assert_allclose(original, scores[cohort, key, person, selected], atol=5e-11, rtol=0)
            value = evaluate_pair(model, xs, xt, labels, alpha)["repeat_r2"]
            records.append((cohort, key, person, alpha, value))
        extra = pd.DataFrame(records, columns=KEY + ["repeat_r2"])
    values = extra.set_index(KEY, verify_integrity=True).repeat_r2.to_dict()
    assert set(values) == set(missing) and np.isfinite(list(values.values())).all()
    scores.update(values)
    return extra


def centered_ranks(x):
    ranks = rankdata(x, axis=-1)
    ranks -= ranks.mean(axis=-1, keepdims=True)
    return ranks / np.linalg.norm(ranks, axis=-1, keepdims=True)


def evaluate_map(rows, scores, indices, counts):
    cohort, key = rows.cohort.iat[0], rows.map_key.iat[0]
    people = rows.target_id.tolist()
    observed = rows.repeat_r2.to_numpy()
    # Each row is one target's operating point, each column a potential donor.
    donors = np.array([[scores[cohort, key, donor, alpha] for donor in people] for alpha in rows.alpha])
    np.testing.assert_allclose(donors.diagonal(), observed, atol=5e-11, rtol=0)
    np.fill_diagonal(donors, 0.0)
    rows = rows.copy()
    rows["cohort_mean_r2"] = donors.sum(axis=1) / (len(rows) - 1)

    # Bootstrap training excludes every sampled copy of the evaluated identity.
    remaining = len(rows) - counts
    assert np.all(remaining > 0)
    cohort_draw = (counts @ donors.T) / remaining
    base_error_draw = (counts * np.abs(cohort_draw - observed)).sum(axis=1) / len(rows)
    rank_y = centered_ranks(observed)
    rank_y_draw = centered_ranks(observed[indices])
    mae_draws, rank_draws, rho = {}, {}, {}
    for method in METHODS:
        pred = rows[method + "_r2"].to_numpy()
        absolute = np.abs(pred - observed)
        rows[method + "_abs_error"] = absolute
        rows["cohort_minus_" + method] = rows.cohort_mean_abs_error - absolute
        if method == "cohort_mean":
            mae_draws[method] = base_error_draw
        else:
            mae_draws[method] = (counts @ absolute) / len(rows)
            rho[method] = float(rank_y @ centered_ranks(pred))
            rank_draws[method] = np.sum(rank_y_draw * centered_ranks(pred[indices]), axis=1)
    return rows, mae_draws, rank_draws, rho


def summarize_maps(cohort, maps, parts):
    frame = pd.concat([p[0] for p in parts])
    people = frame.groupby("target_id", sort=True)
    records = []
    base_mae_draw = np.mean([p[1]["cohort_mean"] for p in parts], axis=0)
    for method in METHODS:
        errors = people[method + "_abs_error"].mean()
        gain = people["cohort_minus_" + method].mean()
        mae_draw = np.mean([p[1][method] for p in parts], axis=0)
        lower, upper = np.quantile(mae_draw, [0.025, 0.975])
        gain_lower, gain_upper = np.quantile(base_mae_draw - mae_draw, [0.025, 0.975])
        record = dict(cohort=cohort, maps=maps, method=method, n_people=len(errors), n_maps=len(parts),
                      mean_abs_error=errors.mean(), mae_low=lower, mae_high=upper,
                      cohort_mae_minus_method=gain.mean(), difference_low=gain_lower,
                      difference_high=gain_upper, n_lower_error_than_cohort=int((gain > 0).sum()))
        if method != "cohort_mean":
            ranks = np.mean([p[2][method] for p in parts], axis=0)
            assert np.isfinite(ranks).all()
            lo, hi = np.quantile(ranks, [0.025, 0.975])
            record.update(mean_within_map_spearman=np.mean([p[3][method] for p in parts]),
                          spearman_low=lo, spearman_high=hi)
        records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--use-archived-scores", action="store_true",
                        help="Read the two extra donor scores bundled with the release instead of refitting them.")
    args = parser.parse_args()
    frame, donor_scores = input_tables()
    extra = complete_donor_scores(frame, donor_scores, args.use_archived_scores)
    map_rows, records = [], []
    for cohort, dataset in frame.groupby("cohort", sort=False):
        people = sorted(dataset.target_id.unique())
        n = len(people)
        rng = np.random.default_rng(BOOT_SEED)
        indices = rng.integers(n, size=(N_BOOT, n))
        counts = np.zeros((N_BOOT, n), dtype=int)
        np.add.at(counts, (np.arange(N_BOOT)[:, None], indices), 1)
        parts = []
        for key, group in dataset.groupby("map_key", sort=True):
            group = group.sort_values("target_id")
            assert group.target_id.tolist() == people
            part = evaluate_map(group, donor_scores, indices, counts)
            parts.append(part)
            records.extend(summarize_maps(cohort, f"map_{key}", [part]))
            map_rows.append(part[0])
        records.extend(summarize_maps(cohort, "ten_maps", parts))
    participants = pd.concat(map_rows).sort_values(["cohort", "target_id", "map_key"])
    values = ["source_r2", "repeat_r2"] + [method + suffix for method in METHODS
                                          for suffix in ("_r2", "_abs_error")]
    values.extend("cohort_minus_" + method for method in METHODS[1:])
    columns = ["cohort", "target_id", "map_key", "alpha"] + values
    archive = pd.read_csv(RESULTS / "jnm-errors/participant_map.csv", dtype={"target_id": str})
    keys = ["cohort", "target_id", "map_key"]
    check = participants.merge(archive, on=keys, validate="one_to_one", how="outer", suffixes=("", "_archive"))
    for name in ("isotropic_abs_error", "regional_abs_error"):
        np.testing.assert_allclose(check[name], check[name + "_archive"], atol=5e-11, rtol=0)
    args.output.mkdir(exist_ok=True, parents=True)
    participants[columns].to_csv(args.output / "participant_map.csv", index=False)
    participants.groupby(["cohort", "target_id"])[values].mean().to_csv(args.output / "participants.csv")
    extra.to_csv(args.output / "additional_donor_scores.csv", index=False)
    summary = pd.DataFrame(records)
    summary.to_csv(args.output / "summary.csv", index=False)
    print(summary.loc[summary.maps.eq("ten_maps")].to_string(index=False))


if __name__ == "__main__":
    main()
