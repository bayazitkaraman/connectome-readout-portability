"""Evaluate the four loss contributions on finite disturbances with known moments."""
import argparse
import csv
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.analysis import LOSS_COMPONENTS, state_comparison


def cases():
    # Enumerating all sign combinations gives exact finite-sample orthogonality.
    y, r, a, b = np.array(list(itertools.product((-1., 1.), repeat=4))).T
    c = np.sqrt(.002)
    second_state = y * r
    source = np.column_stack(((y + c * r - second_state) / 2, second_state))
    labels = y[:, None]
    slopes = np.array([2., 1.])
    scan = SimpleNamespace(
        weights=np.array([[[2.], [1.], [0.]]]), train_mean=source.mean(axis=0),
        train_sd=source.std(axis=0), train_varied=np.array([True, True]),
        train_rms=np.sqrt(source.var(axis=0).mean()),
    )
    # The state_comparison interface also accepts calibration states for an
    # auxiliary adapted score. The unaligned diagnostic does not use them.
    calibration = np.random.default_rng(20261129).standard_normal((128, 2))
    np.testing.assert_allclose(source @ slopes - y, c * r, atol=2e-15)
    disturbances = [
        ("isotropic", .1*a, .1*b, [.050, 0., 0., 0.]),
        ("unequal_region_powers", 3*c*a, c*b, [.050, .024, 0., 0.]),
        ("correlated_regions", 3*c*a, c*a, [.050, .024, .024, 0.]),
        ("aligned_with_source_error", 3*c*r, c*r, [.050, .024, .024, .028]),
        ("reversed_alignment", -3*c*r, -c*r, [.050, .024, .024, -.028]),
    ]
    for name, first, second, expected in disturbances:
        delta = np.column_stack((first, second))
        np.testing.assert_allclose(np.mean(delta**2), .01, atol=2e-15)
        row = state_comparison(source, source + delta, labels, scan, 0, calibration)
        observed = [row[key] for key in LOSS_COMPONENTS] + [row["repeat_loss"]]
        prediction = expected + [sum(expected)]
        np.testing.assert_allclose(observed, prediction, rtol=0, atol=2e-14)
        np.testing.assert_allclose(sum(observed[:4]), observed[-1], rtol=0, atol=2e-14)
        yield name, prediction, observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results/planted-loss-diagnostic/validation.csv")
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = (*LOSS_COMPONENTS, "repeat_loss")
    rows = list(cases())
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["disturbance", *["expected_" + k for k in fields], *["observed_" + k for k in fields]])
        for name, prediction, observed in rows:
            writer.writerow([name, *prediction, *observed])
    max_error = max(abs(x - y) for _, expected, observed in rows for x, y in zip(expected, observed))
    print(f"Verified {len(rows)} disturbances across {len(fields)} values. Maximum absolute error {max_error:.3g} R².")


if __name__ == "__main__":
    main()
