"""Compare covariance and parcel alignment on the same held-out repeat-scan signals."""
import json
import os
from pathlib import Path

for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from alignment_ten_maps import MAP_KEYS, N_BOOTSTRAP, weights
from unlabeled_parcel_alignment import (
    BOOTSTRAP_SEED, CALIBRATION_N, CALIBRATION_ROLE, fresh_test,
    moment_map, pilot, r_squared, read_graphs, transfer,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "coral-ten-maps"
SHRINKAGES = (0.01, 0.001, 0.10)
KEYS = ["cohort", "target_id", "map_key"]
METRICS = ["source_r2", "untouched_r2", "parcel_r2", "coral_r2",
           "coral_minus_parcel", "coral_minus_untouched"]


def covariance_spectrum(centered):
    covariance = centered.T @ centered / len(centered)
    eigenvalues, vectors = np.linalg.eigh(covariance)
    mean_variance = covariance.trace() / len(covariance)
    if mean_variance <= 0 or eigenvalues[0] < -1e-12 * eigenvalues[-1]:
        raise ValueError("A covariance on varying parcels is numerically invalid.")
    return np.maximum(0., eigenvalues), vectors, mean_variance


def regularized_power(spectrum, shrinkage, power):
    values, vectors, mean_variance = spectrum
    regularized = (1 - shrinkage) * values + shrinkage * mean_variance
    return (vectors * regularized**power) @ vectors.T


def score_pair(source, target, mapping, ref):
    training = pilot.simulate(source, mapping, ref.source_train_stream, 0, pilot.FIT_N)
    model = pilot.RidgeFamily.from_design(training)
    slopes = weights(model, ref.alpha)
    calibration = pilot.simulate(target, mapping, ref.target_stream, CALIBRATION_ROLE, CALIBRATION_N)[0]
    train = training[0]
    source_mean, target_mean, scale, source_constant, target_constant = moment_map(train, calibration)
    active = ~(source_constant | target_constant)
    if active.any():
        source_spectrum = covariance_spectrum((train - source_mean)[:, active])
        target_spectrum = covariance_spectrum((calibration - target_mean)[:, active])
    transforms = {}
    for shrinkage in SHRINKAGES:
        if active.any():
            transforms[shrinkage] = (regularized_power(target_spectrum, shrinkage, -0.5)
                                     @ regularized_power(source_spectrum, shrinkage, 0.5))

    # Test states enter only after the alignment transforms are fitted.
    source_test, source_labels = fresh_test(source, mapping, ref.target_stream)
    target_test, target_labels = fresh_test(target, mapping, ref.target_stream)
    np.testing.assert_array_equal(source_labels, target_labels)
    labels = source_labels[:, :len(pilot.DELAYS)]

    def score(states):
        return r_squared(labels, (states - model.mx) @ slopes + model.my)

    centered_test = target_test - target_mean
    source_score = score(source_test)
    untouched_score = score(target_test)
    parcel_score = score(source_mean + centered_test * scale)
    records = []
    for shrinkage in SHRINKAGES:
        adapted = np.broadcast_to(source_mean, target_test.shape).copy()
        if active.any():
            adapted[:, active] += centered_test[:, active] @ transforms[shrinkage]
        coral_score = score(adapted)
        records.append(dict(shrinkage=shrinkage, active_parcels=int(active.sum()),
                            source_r2=source_score, untouched_r2=untouched_score,
                            parcel_r2=parcel_score, coral_r2=coral_score,
                            coral_minus_parcel=coral_score - parcel_score,
                            coral_minus_untouched=coral_score - untouched_score))
    np.testing.assert_array_equal([ref.constant_source_parcels, ref.constant_target_parcels],
                                  [source_constant.sum(), target_constant.sum()])
    return records


def evaluate(cohort, reference, maps):
    scans, ids, half = read_graphs(cohort)
    networks = [(pilot.reservoir(source, transfer.GAIN), pilot.reservoir(target, transfer.GAIN))
                for source, target in zip(scans[0], scans[1])]
    rows = []
    for key in MAP_KEYS:
        mapping = pilot.input_map(scans.shape[-1], key)
        logged = maps[(maps.cohort == cohort) & (maps.map_key == key)]
        expected = np.zeros(scans.shape[-1])
        expected[logged.atlas_index_zero_based] = logged.input_weight
        np.testing.assert_array_equal(mapping[0][0], expected)
        for index, (participant, (source, repeat)) in enumerate(zip(ids, networks)):
            person = str(participant)
            ref = reference.loc[(cohort, person, key)]
            np.testing.assert_array_equal([ref.source_train_stream, ref.target_stream,
                                           ref.target_calibration_role, ref.unlabeled_target_rows],
                                          [10000 + index, 10000 + index + len(ids),
                                           CALIBRATION_ROLE, CALIBRATION_N])
            for scored in score_pair(source, repeat, mapping, ref):
                rows.append(dict(cohort=cohort, target_id=person, map_key=key, scan_half=half,
                                 alpha=ref.alpha, source_train_stream=ref.source_train_stream,
                                 target_stream=ref.target_stream, **scored))
        print(f"{cohort} map {key} complete", flush=True)
    return rows


def summarize(frame, means):
    rows = []
    for (cohort, shrinkage), scores in frame.groupby(["cohort", "shrinkage"], sort=False):
        people = means[(means.cohort == cohort) & (means.shrinkage == shrinkage)]
        settings = [("ten_maps", people)]
        settings.extend((f"map_{key}", group) for key, group in scores.groupby("map_key"))
        for name, group in settings:
            group = group.sort_values("target_id")
            values = group[METRICS].to_numpy()
            draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(group), size=(N_BOOTSTRAP, len(group)))
            bounds = np.quantile(values[draws].mean(axis=1), [.025, .975], axis=0)
            row = dict(cohort=cohort, shrinkage=shrinkage, setting=name, n_people=len(group),
                       n_coral_above_parcel=int((group.coral_minus_parcel > 0).sum()),
                       n_coral_above_untouched=int((group.coral_minus_untouched > 0).sum()))
            for i, metric in enumerate(METRICS):
                row[metric] = values[:, i].mean()
                row[metric + "_low"], row[metric + "_high"] = bounds[:, i]
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    archive = pd.read_csv(RESULTS / "alignment-ten-maps/participant_map.csv", dtype={"target_id": str})
    reference = archive.set_index(KEYS, verify_integrity=True).sort_index()
    maps = pd.read_csv(RESULTS / "headline-robustness/input_maps.csv")
    frame = pd.DataFrame(evaluate("nki", reference, maps) + evaluate("bnu1", reference, maps))
    frame.set_index(KEYS + ["shrinkage"], verify_integrity=True)
    assert len(frame) == 820 * len(SHRINKAGES) and np.isfinite(frame[METRICS]).all().all()
    primary = frame[frame.shrinkage == SHRINKAGES[0]].set_index(KEYS).sort_index()
    pd.testing.assert_index_equal(primary.index, reference.index)
    assert primary.groupby(["cohort", "target_id"]).size().eq(10).all()
    error = {metric: float((primary[metric] - reference[original]).abs().max())
             for metric, original in (("source_r2", "source_r2"), ("untouched_r2", "untouched_r2"),
                                      ("parcel_r2", "aligned_r2"))}
    if max(error.values()) > 1e-10:
        raise AssertionError(f"Archived parcel-alignment comparison differs: {error}")
    means = frame.groupby(["cohort", "target_id", "shrinkage"], as_index=False)[METRICS].mean()
    summary = summarize(frame, means)
    checks = dict(primary_shrinkage=SHRINKAGES[0], sensitivity_shrinkage=SHRINKAGES[1:],
                  unique_pairs=len(primary), n_maps=len(MAP_KEYS), source_training_rows=pilot.FIT_N,
                  unlabeled_target_rows=CALIBRATION_N, calibration_role=CALIBRATION_ROLE,
                  test_streams=pilot.TEST_STREAMS, rows_per_test_stream=pilot.TEST_N,
                  bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=N_BOOTSTRAP,
                  max_abs_difference_from_parcel_archive=error)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, data in (("participant_map", frame), ("participant_mean", means), ("summary", summary)):
        data.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "validation.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    selected = summary[summary.setting == "ten_maps"]
    print(selected[["cohort", "shrinkage", "parcel_r2", "coral_r2", "coral_minus_parcel",
                    "coral_minus_parcel_low", "coral_minus_parcel_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
