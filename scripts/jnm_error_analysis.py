"""Measure error in the expected recall under the two independent noise controls."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


STUDY = Path(__file__).resolve().parents[1]
KEY = ["cohort", "target_id", "map_key"]
COUNTS = {"nki": 25, "bnu1": 57}
METRICS = [
    "isotropic_signed_error", "regional_signed_error", "isotropic_abs_error",
    "regional_abs_error", "absolute_error_reduction",
]
BOOT_SEED = 20261129
N_BOOT = 10_000


def participant_maps(results):
    regional = pd.read_csv(results / "regional-noise/participant_map.csv", dtype={"target_id": str})
    headline = pd.read_csv(results / "headline-robustness/people.csv", dtype={"target_id": str})
    native = headline.loc[headline.setting.str.fullmatch(r"map_1[0-9]") & headline.rule.eq("retuned")]
    assert native.representation.eq("native").all() and native.radius.eq(0.9).all()
    assert native.setting.eq("map_" + native.map_key.astype(str)).all()
    ref = native[KEY + ["alpha", "source_r2", "noise_r2", "repeat_r2"]]
    paired = regional.merge(ref, on=KEY, validate="one_to_one", suffixes=("", "_ref"), how="outer")
    assert len(paired) == 820 and not paired.isna().any().any()
    assert paired.groupby("cohort").target_id.nunique().to_dict() == COUNTS
    assert paired.groupby(["cohort", "target_id"]).size().eq(10).all()
    assert set(paired.map_key) == set(range(10, 20))
    np.testing.assert_allclose(paired.alpha, paired.alpha_ref, rtol=0, atol=0)
    np.testing.assert_allclose(paired.source_r2, paired.source_r2_ref, rtol=0, atol=5e-11)
    np.testing.assert_allclose(paired.source_r2 - paired.repeat_loss, paired.repeat_r2, rtol=0, atol=5e-11)
    np.testing.assert_allclose(paired.source_r2 - paired.isotropic_loss, paired.noise_r2, rtol=0, atol=5e-11)
    np.testing.assert_allclose(paired.source_r2 - paired.diagonal_loss, paired.diagonal_r2, rtol=0, atol=5e-11)
    paired["isotropic_signed_error"] = paired.noise_r2 - paired.repeat_r2
    paired["regional_signed_error"] = paired.diagonal_r2 - paired.repeat_r2
    np.testing.assert_allclose(paired.isotropic_signed_error, paired.repeat_minus_isotropic, rtol=0, atol=5e-11)
    np.testing.assert_allclose(paired.regional_signed_error, paired.repeat_minus_diagonal, rtol=0, atol=5e-11)
    paired["isotropic_abs_error"] = paired.isotropic_signed_error.abs()
    paired["regional_abs_error"] = paired.regional_signed_error.abs()
    paired["absolute_error_reduction"] = paired.isotropic_abs_error - paired.regional_abs_error
    return paired[KEY + METRICS].sort_values(KEY)


def summarize(cohort, maps, people):
    values = people[METRICS].to_numpy()
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(len(people), size=(N_BOOT, len(people)))
    lower, upper = np.quantile(values[idx].mean(axis=1), [0.025, 0.975], axis=0)
    mean = values.mean(axis=0)
    return [
        dict(cohort=cohort, maps=maps, metric=metric, n_people=len(people),
             estimate=mean[j], lower=lower[j], upper=upper[j],
             n_positive=int(np.sum(values[:, j] > 0)), n_equal_zero=int(np.sum(values[:, j] == 0)))
        for j, metric in enumerate(METRICS)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY / "results")
    args = parser.parse_args()
    frame = participant_maps(args.results)
    people = frame.groupby(["cohort", "target_id"], sort=True)[METRICS].mean().reset_index()
    rows = []
    for cohort in COUNTS:
        rows.extend(summarize(cohort, "ten_maps", people.loc[people.cohort.eq(cohort)]))
        for key, block in frame.loc[frame.cohort.eq(cohort)].groupby("map_key"):
            rows.extend(summarize(cohort, f"map_{key}", block))
    summary = pd.DataFrame(rows)
    out = args.results / "jnm-errors"
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "participant_map.csv", index=False)
    people.to_csv(out / "participants.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.loc[summary.maps.eq("ten_maps")].to_string(index=False))


if __name__ == "__main__":
    main()
