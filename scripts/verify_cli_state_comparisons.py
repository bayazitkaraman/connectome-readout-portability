"""Check the forward native CLI state comparison against the independent study pipeline."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def verify(include_regional=False):
    shifts = pd.read_csv(RESULTS / "portability-path/shift_people.csv", dtype={"source_id": str})
    align = pd.read_csv(RESULTS / "portability-baseline/people.csv", dtype={"target_id": str})
    if include_regional:
        regional = pd.read_csv(RESULTS / "regional-noise/participant_map.csv", dtype={"target_id": str})
    report = {}
    for cohort, directory, penalty in (("nki", "cli-state-nki", 10.), ("bnu1", "cli-state-beijing", 1.)):
        run = json.loads((RESULTS / directory / "run.json").read_text())
        visits = list(map(str, run["visits"]))
        cli = pd.read_csv(RESULTS / directory / "state_pairs.csv",
                          dtype={"subject": str, "source_visit": str, "target_visit": str})
        forward = cli[(cli.source_visit == visits[0]) & (cli.target_visit == visits[1])].set_index("subject")
        ref = shifts[(shifts.cohort == cohort) & (shifts.rung == "between_visit")
                     & (shifts.task == "linear") & (shifts.alpha == penalty)].set_index("source_id")
        aligned = align[align.cohort == cohort].set_index("target_id")
        people = run["subjects"]
        assert sorted(people) == sorted(forward.index) == sorted(ref.index) == sorted(aligned.index)
        assert forward.penalty.eq(penalty).all()
        errors = {}
        checks = [
            ("displacement_pct", ref.shift_pct), ("source_r2", ref.source_r2),
            ("repeat_r2", ref.target_r2), ("isotropic_r2", ref.isotropic_r2),
            ("spatial_loss", ref.actual_output_shift), ("error_cross_term", ref.error_cross_term),
            ("aligned_r2", aligned.aligned_r2),
        ]
        if include_regional:
            native = regional[(regional.cohort == cohort) & (regional.map_key == 10)].set_index("target_id")
            assert sorted(native.index) == sorted(people) and native.alpha.eq(penalty).all()
            component_sum = cli[["isotropic_loss", "regional_minus_isotropic", "spatial_minus_regional",
                                 "error_cross_term"]].sum(axis=1, skipna=False)
            np.testing.assert_allclose(component_sum, cli.source_r2-cli.repeat_r2, rtol=1e-10, atol=1e-10)
            errors["both_directions_component_sum"] = float(np.abs(component_sum-cli.repeat_loss).max())
            checks.extend([
                ("isotropic_loss", native.isotropic_loss),
                ("regional_loss", native.diagonal_loss),
                ("regional_r2", native.diagonal_r2),
                ("regional_minus_isotropic", native.diagonal_minus_isotropic),
                ("spatial_minus_regional", native.spatial_minus_diagonal),
                ("repeat_loss", native.repeat_loss),
            ])
        for field, reference in checks:
            difference = forward.loc[people, field].to_numpy() - reference.loc[people].to_numpy()
            np.testing.assert_allclose(difference,0,rtol=0,atol=1e-10)
            errors[field] = float(np.abs(difference).max())
        report[cohort] = dict(people=len(people), input_sha256=run["input_sha256"], max_absolute_error=errors)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regional", action="store_true", help="also verify the four-part loss after the regional-noise analysis")
    print(json.dumps(verify(parser.parse_args().regional), indent=2, allow_nan=False))
