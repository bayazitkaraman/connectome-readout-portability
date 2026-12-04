"""External check with HNU1 sessions 1 and 2, using the existing benchmark procedures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent


def load_graphs():
    manifest = pd.read_csv(OUT/"manifest.csv", dtype={"person": str})
    people = sorted(manifest.person.unique())
    matrices = np.zeros((2, len(people), 83, 83))
    for row in manifest.itertuples():
        path = OUT/"raw"/row.filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256
        edges = np.loadtxt(path)
        assert np.isfinite(edges).all() and (edges == edges.astype(int)).all()
        a, b, weight = edges.astype(int).T
        assert (a >= 1).all() and (a < b).all() and (b <= 83).all() and (weight > 0).all()
        assert len(np.unique(edges[:, :2], axis=0)) == len(weight)
        mat = matrices[row.visit-1, people.index(row.person)]
        mat[a-1, b-1] = mat[b-1, a-1] = weight
    return people, matrices


def wiring(people, matrices):
    u, v = np.triu_indices(83, 1)
    edges = matrices[:, :, u, v].copy()
    edges -= edges.mean(axis=2, keepdims=True)
    edges /= np.linalg.norm(edges, axis=2, keepdims=True)
    corr = edges[1] @ edges[0].T
    other = corr.copy()
    np.fill_diagonal(other, -np.inf)
    return pd.DataFrame(dict(participant=people, own=np.diag(corr),
                             nearest_other=other.max(axis=1),
                             own_closest=np.diag(corr)>other.max(axis=1)))


def main(project):
    sys.path[:0] = [str(project/"scripts"), str(project)]
    from alignment_penalty_grid import MAP_KEYS, analyze, case_scores, pilot
    from matched_penalty_diagnostic import score_at_penalties
    people, matrices = load_graphs()
    wc = wiring(people, matrices)
    wc.to_csv(OUT/"wiring.csv", index=False)
    nets = [(pilot.reservoir(a, .9), pilot.reservoir(b, .9)) for a, b in zip(*matrices)]
    paths, diagnostics = [], []
    for key in MAP_KEYS:
        mapping = pilot.input_map(83, key)
        for i, (source, target) in enumerate(nets):
            training_key = 13000+i
            test_key = training_key+len(people)
            identity = dict(dataset="hangzhou", target_id=people[i], map_key=key)
            inputs = (source, target, mapping, training_key, test_key)
            paths.extend(dict(**identity, **row) for row in case_scores(*inputs))
            diagnostics.extend(dict(**identity, **row) for row in score_at_penalties(*inputs, [1., 10.]))
        print(f"Scored map {key}", flush=True)
    frame = pd.DataFrame(paths)
    diag = pd.DataFrame(diagnostics)
    check = diag.merge(frame, on=["dataset","target_id","map_key","method","alpha"], validate="one_to_one")
    assert len(frame) == 5400 and len(check) == 1800
    np.testing.assert_allclose(check.repeat_r2_x, check.repeat_r2_y, atol=1e-11)
    np.testing.assert_allclose(diag[["overall","regional","joint","cross"]].sum(axis=1), diag.total, atol=1e-11)
    diag.to_csv(OUT/"diagnostic.csv.gz", index=False)
    frame.to_csv(OUT/"fixed_participant_scores.csv.gz", index=False)
    diag.groupby(["alpha","method"])[["repeat_r2","source_r2","overall","regional","joint","cross","total"]].mean().to_csv(OUT/"four_terms.csv")
    analysis = analyze(frame)
    for name, table in analysis.items():
        table.to_csv(OUT/(name+".csv"), index=False)
    print(analysis["contrasts"].to_string(index=False), flush=True)
    print(wc.mean(numeric_only=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, default=OUT.parents[3])
    main(p.parse_args().project.resolve())
