"""Reproduce fitted-score ICCs and cross two fresh input families with both visits."""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SEED = 20261119
BOOT_SEED = 20261120
TASK = SimpleNamespace(task="recall", lags=list(range(1, 11)), warmup=200,
                       train_steps=2352, validation_steps=1176, test_steps=512, test_streams=4)


def pair_metrics(cohort, name, first, second, reliability, intervals):
    data = np.column_stack((first, second))
    return dict(cohort=cohort, comparison=name, n=len(first), first_mean=first.mean(),
                second_mean=second.mean(), rms_difference=np.sqrt(np.mean((first - second)**2)),
                **reliability(first, second), **intervals(data))


def score_changes(cohort, fresh):
    # fresh axes are participant, visit and input family; the families are independent.
    within_study = (fresh[:, :, 1] - fresh[:, :, 0])**2 / 2
    visit_differences = fresh[:, 1, :] - fresh[:, 0, :]
    same_stream = (visit_differences**2).mean(axis=1)
    crossed = ((fresh[:, 1, 1] - fresh[:, 0, 0])**2 + (fresh[:, 1, 0] - fresh[:, 0, 1])**2) / 2
    measures = {
        "visit1_stream_variance": within_study[:, 0], "visit2_stream_variance": within_study[:, 1],
        "same_stream_squared_visit_difference": same_stream,
        "different_stream_squared_visit_difference": crossed,
        "stream_averaged_squared_visit_difference_cross_product": visit_differences.prod(axis=1)
    }
    n = len(fresh)
    draws = np.random.default_rng(BOOT_SEED).integers(n, size=(10000, n))
    out = []
    for name, values in measures.items():
        lo, hi = np.quantile(values[draws].mean(axis=1), [.025, .975])
        out.append(dict(cohort=cohort, measure=name, n=n, mean=values.mean(), lower95=lo, upper95=hi))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=HERE.parents[3])
    ap.add_argument("--output", type=Path, default=HERE)
    args = ap.parse_args()
    root, out = args.project_root.resolve(), args.output.resolve()
    sys.path.insert(0, str(root))
    from benchmark import analysis
    from benchmark.metrics import reliability
    from benchmark.study_reliability import intervals

    out.mkdir(parents=True, exist_ok=True)
    TASK.penalties = analysis.DEFAULT_GRID
    score_file = root / "results/pipeline-robustness/fitted_score_reliability_people.csv"
    with score_file.open(encoding="utf-8", newline="") as fh:
        archived = {(r["cohort"], r["subject"], int(r["visit"])): r for r in csv.DictReader(fh)
                    if r["task"] == "recall"}
    data_paths = {
        "nki": ("data/nki/nki_reference.npz", "odd"),
        "bnu1": ("data/replication_candidates/corr/bnu1_dkt_retest.npz", None)
    }
    people, summaries, decomposed, checks = [], [], [], {}
    with threadpool_limits(limits=1):
        for cohort_number, (cohort, (filename, half)) in enumerate(data_paths.items()):
            path = root / filename
            graphs, subjects, visits, regions = analysis.load_data(path, half)
            n = len(subjects)
            mapping = analysis.make_map(SEED, 10, len(regions), 8)
            scores = np.empty((n, 2, 3))
            archive_error = 0.
            for v, visit_graphs in enumerate(graphs):
                for i, graph in enumerate(visit_graphs):
                    reference = archived[cohort, subjects[i], v + 1]
                    keys = (10000 + v * n + i, 7210000 + cohort_number*10000 + i,
                            7310000 + cohort_number*10000 + i)
                    for b, (name, key) in enumerate(zip(("original", "A", "B"), keys)):
                        net = analysis.pilot.reservoir(graph, .90)
                        scan = analysis.fit_scan(net, mapping, TASK, SEED, key)
                        local_r2 = scan.test.r2(scan.weights[[scan.local]]).mean()
                        alpha = TASK.penalties[scan.local]
                        scores[i, v, b] = local_r2
                        if b == 0:
                            archive_error = max(archive_error, abs(local_r2 - float(reference["local_r2"])))
                            if not np.isclose(alpha, float(reference["local_alpha"]), rtol=1.e-12, atol=0.):
                                raise ValueError(f"Archive penalty differs for {subjects[i]}, {v+1}.")
                        people.append(dict(cohort=cohort, subject=subjects[i], visit=v + 1,
                                           session=visits[v], stream_family=name, stream_key=key,
                                           local_alpha=alpha, fitted_test_r2=local_r2))
            if archive_error > 1.e-7:
                raise AssertionError(f"Archived {cohort} scores differed by {archive_error}.")
            fresh = scores[:, :, 1:]
            checks[cohort] = dict(n=n, archive_max_error=archive_error, data_file=filename,
                                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            comparisons = {
                "published_visits_independent_streams": (scores[:, 0, 0], scores[:, 1, 0]),
                "within_visit1_A_vs_B": (fresh[:, 0, 0], fresh[:, 0, 1]),
                "within_visit2_A_vs_B": (fresh[:, 1, 0], fresh[:, 1, 1]),
                "between_visits_matched_A": (fresh[:, 0, 0], fresh[:, 1, 0]),
                "between_visits_matched_B": (fresh[:, 0, 1], fresh[:, 1, 1]),
                "between_visits_independent_AB": (fresh[:, 0, 0], fresh[:, 1, 1]),
                "between_visits_independent_BA": (fresh[:, 0, 1], fresh[:, 1, 0]),
                "between_visits_after_averaging_streams": (fresh[:, 0].mean(axis=1), fresh[:, 1].mean(axis=1)),
            }
            summaries.extend(pair_metrics(cohort, name, a, b, reliability, intervals)
                             for name, (a, b) in comparisons.items())
            decomposed.extend(score_changes(cohort, fresh))
            print(f"Completed {cohort}: {n} participants, max archive discrepancy {archive_error:.3g}.", flush=True)
    analysis.write_rows(out / "fitted_scores.csv", people)
    analysis.write_rows(out / "agreement.csv", summaries)
    analysis.write_rows(out / "squared_changes.csv", decomposed)
    meta = dict(seed=SEED, bootstrap_seed=BOOT_SEED, bootstrap_draws=10000, map=10,
                settings=vars(TASK) | {"penalties": TASK.penalties.tolist()},
                archive=checks, software=dict(python=platform.python_version(), numpy=np.__version__,
                                              scipy=scipy.__version__))
    (out / "settings.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
