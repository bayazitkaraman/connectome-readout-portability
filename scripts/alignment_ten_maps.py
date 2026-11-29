"""Test the original unlabeled parcel alignment on all ten native-atlas input maps."""
import json
import os
from pathlib import Path

for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

from headline_robustness import MAP_KEYS, weights
from unlabeled_parcel_alignment import (
    BOOTSTRAP_SEED, CALIBRATION_N, CALIBRATION_ROLE, fresh_test, moment_map,
    pilot, r_squared, read_graphs, transfer,
)
import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "alignment-ten-maps"
SCORES = ["source_r2", "untouched_r2", "aligned_r2", "delta_r2"]
N_BOOTSTRAP = 10_000


def score_participant(source_net, target_net, mapping, source_stream, target_stream, alpha):
    train, train_labels = pilot.simulate(source_net, mapping, source_stream, 0, pilot.FIT_N)
    model = pilot.RidgeFamily.from_design((train, train_labels))
    slopes = weights(model, alpha)
    calibration = pilot.simulate(target_net, mapping, target_stream, CALIBRATION_ROLE, CALIBRATION_N)[0]
    source_mean, target_mean, scale, constant_source, constant_target = moment_map(train, calibration)
    source_test, source_labels = fresh_test(source_net, mapping, target_stream)
    target_test, target_labels = fresh_test(target_net, mapping, target_stream)
    np.testing.assert_array_equal(source_labels, target_labels)
    labels = source_labels[:, :len(pilot.DELAYS)]
    assert len(calibration) == CALIBRATION_N and len(labels) == pilot.TEST_STREAMS * pilot.TEST_N
    aligned_test = source_mean + (target_test - target_mean) * scale
    scores = [r_squared(labels, (states - model.mx) @ slopes + model.my)
              for states in (source_test, target_test, aligned_test)]
    assert np.isfinite(scores).all()
    return dict(source_r2=scores[0], untouched_r2=scores[1], aligned_r2=scores[2],
                delta_r2=scores[2]-scores[1], constant_source_parcels=int(constant_source.sum()),
                constant_target_parcels=int(constant_target.sum()))


def evaluate(cohort, archive, maps):
    graphs, ids, half = read_graphs(cohort)
    networks = [(pilot.reservoir(first, transfer.GAIN), pilot.reservoir(second, transfer.GAIN))
                for first, second in zip(graphs[0], graphs[1])]
    records = []
    for key in MAP_KEYS:
        mapping = pilot.input_map(graphs.shape[-1], key)
        logged_map = maps[(maps.cohort == cohort) & (maps.map_key == key)]
        expected_map = np.zeros(graphs.shape[-1])
        assert len(logged_map) == 8
        expected_map[logged_map.atlas_index_zero_based] = logged_map.input_weight
        np.testing.assert_array_equal(mapping[0][0], expected_map)
        for i, (participant, (source, repeat)) in enumerate(zip(ids, networks)):
            identity = str(participant)
            reference = archive.loc[(cohort, key, identity)]
            source_stream = 10000 + i
            target_stream = source_stream + len(ids)
            scores = score_participant(source, repeat, mapping, source_stream, target_stream, reference.alpha)
            np.testing.assert_allclose([scores["source_r2"], scores["untouched_r2"]],
                                       [reference.source_r2, reference.repeat_r2], rtol=0, atol=1e-10)
            records.append(dict(cohort=cohort, target_id=identity, map_key=key, scan_half=half,
                                alpha=reference.alpha, source_train_stream=source_stream,
                                target_stream=target_stream, target_calibration_role=CALIBRATION_ROLE,
                                unlabeled_target_rows=CALIBRATION_N, **scores))
        print(f"{cohort}: map {key} completed", flush=True)
    return records


def summarize(frame, participant_means):
    rows = []
    for cohort, group in frame.groupby("cohort", sort=False):
        averaged = participant_means[participant_means.cohort == cohort]
        partitions = [("ten_maps", averaged)]
        partitions.extend((f"map_{key}", part) for key, part in group.groupby("map_key"))
        for setting, entries in partitions:
            scores = entries.sort_values("target_id")[SCORES].to_numpy()
            indices = np.random.default_rng(BOOTSTRAP_SEED).integers(len(scores), size=(N_BOOTSTRAP, len(scores)))
            boot = scores[indices].mean(axis=1)
            row = dict(cohort=cohort, setting=setting, n_people=len(scores),
                       maps_per_person=10 if setting == "ten_maps" else 1,
                       n_improved=int((scores[:, 3] > 0).sum()))
            for j, metric in enumerate(SCORES):
                row[metric] = scores[:, j].mean()
                row[metric+"_low"], row[metric+"_high"] = np.quantile(boot[:,j], [.025, .975])
            for j, label in ((1, "untouched"), (2, "aligned")):
                row[label+"_retention"] = scores[:, j].mean() / scores[:, 0].mean()
                row[label+"_retention_low"], row[label+"_retention_high"] = np.quantile(
                    boot[:, j] / boot[:, 0], [.025, .975])
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    root = RESULTS / "headline-robustness"
    identifiers = {"target_id":str}
    archive = pd.read_csv(root/"people.csv", dtype=identifiers)
    archive = archive[archive.setting.str.startswith("map_") & archive.rule.eq("retuned")]
    keys = ["cohort", "map_key", "target_id"]
    archive = archive.set_index(keys, verify_integrity=True)
    maps = pd.read_csv(root/"input_maps.csv")
    records = []
    for cohort in ("nki", "bnu1"):
        records.extend(evaluate(cohort, archive, maps))
    frame = pd.DataFrame(records)
    indexed = frame.set_index(keys, verify_integrity=True).sort_index()
    archive = archive.sort_index()
    pd.testing.assert_index_equal(indexed.index, archive.index)
    assert len(frame) == 820 and frame.groupby(["cohort", "target_id"]).size().eq(10).all()
    original = pd.read_csv(RESULTS/"portability-baseline"/"people.csv", dtype=identifiers)
    original = original.set_index(["cohort","target_id"], verify_integrity=True).sort_index()
    repeat_original = indexed.xs(10, level="map_key")
    pd.testing.assert_index_equal(original.index, repeat_original.index)
    original_errors = {metric: float((repeat_original[metric] - original[metric]).abs().max())
                       for metric in SCORES}
    for name in ["alpha","source_train_stream","target_stream","target_calibration_role",
                 "unlabeled_target_rows","constant_source_parcels","constant_target_parcels"]:
        np.testing.assert_array_equal(original[name], repeat_original[name])
    assert max(original_errors.values()) < 1e-10
    people = frame.groupby(["cohort","target_id"], as_index=False)[SCORES].mean()
    summary = summarize(frame, people)
    validation = dict(n_participant_maps=len(frame), n_original_participants=len(original),
                      cohort_counts=people.groupby("cohort").size().to_dict(),
                      input_map_keys=list(MAP_KEYS), simulation_seed=pilot.SEED,
                      reservoir_radius=transfer.GAIN, source_training_rows=pilot.FIT_N,
                      target_calibration_role=CALIBRATION_ROLE, unlabeled_target_rows=CALIBRATION_N,
                      test_role=61, test_streams=pilot.TEST_STREAMS, rows_per_test_stream=pilot.TEST_N,
                      bootstrap_seed=BOOTSTRAP_SEED, bootstrap_draws=N_BOOTSTRAP,
                      max_original_map_score_errors=original_errors,
                      max_archived_frozen_error=float((indexed.untouched_r2-archive.repeat_r2).abs().max()),
                      max_archived_source_error=float((indexed.source_r2-archive.source_r2).abs().max()))
    OUT.mkdir(exist_ok=True, parents=True)
    for name, table in [("participant_map",frame), ("participant_mean",people), ("summary",summary)]:
        table.to_csv(OUT/f"{name}.csv", index=False)
    (OUT/"validation.json").write_text(json.dumps(validation, indent=2)+"\n", encoding="utf-8")
    print(summary.query("setting == 'ten_maps'").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
