"""Build the six-penalty recall figure and the outcome-independent worked example."""
import argparse
import io
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


DATASETS = {
    "nki_deterministic": ("NKI deterministic", 25),
    "nki_probabilistic": ("NKI probabilistic", 25),
    "beijing": ("Beijing", 57),
}
METHODS = {
    "unaligned": ("Unaligned", "#5b5d61", "^", "--"),
    "parcel": ("Parcel rescaling", "#0072b2", "s", "-"),
    "coral": ("CORAL", "#c15709", "o", "-"),
}
PENALTIES = [0.1, 0.3, 1, 3, 10, 30]
TERMS = ["overall", "regional", "joint", "cross"]
SEED = 20261129
N_BOOT = 10_000


def read_table(source, path):
    """Read from the unpacked project, the code archive, or the JNM submission ZIP."""
    if source.is_dir():
        return pd.read_csv(source / path, dtype={"target_id": str})
    with zipfile.ZipFile(source) as z:
        if "Supplementary_code_and_data.zip" in z.namelist():
            with zipfile.ZipFile(io.BytesIO(z.read("Supplementary_code_and_data.zip"))) as data_zip:
                data = data_zip.read(path)
        else:
            data = z.read(path)
    return pd.read_csv(io.BytesIO(data), compression="gzip" if path.endswith(".gz") else None,
                       dtype={"target_id": str})


def summarize(source, external, datasets):
    base = "results/alignment-penalty-grid/"
    observations = read_table(source, base + "participant_map_scores.csv.gz")
    assert len(observations) == 19_260
    fixed = read_table(source, base + "fixed_cells.csv")
    choices = read_table(source, base + "choices.csv")
    tuned = read_table(source, base + "performance.csv")
    if external is not None:
        external_scores = read_table(external, "fixed_participant_scores.csv.gz")
        assert len(external_scores) == 5_400
        observations = pd.concat([observations, external_scores], ignore_index=True)
        fixed = pd.concat([fixed, read_table(external, "fixed_cells.csv")], ignore_index=True)
        choices = pd.concat([choices, read_table(external, "choices.csv")], ignore_index=True)
        tuned = pd.concat([tuned, read_table(external, "performance.csv")], ignore_index=True)
    keys = ["dataset", "target_id", "map_key", "method", "alpha"]
    assert not observations.duplicated(keys).any()
    assert observations.repeat_r2.notna().all()
    person_means = observations.groupby(["dataset", "target_id", "method", "alpha"]).repeat_r2
    assert person_means.size().eq(10).all()
    person_means = person_means.mean().reset_index()
    rows = []
    for dataset, (_, n) in datasets.items():
        g = person_means[person_means.dataset.eq(dataset)]
        data = g.pivot(index="target_id", columns=["method", "alpha"], values="repeat_r2")
        assert data.shape == (n, 18) and not data.isna().any().any()
        counts = np.random.default_rng(SEED).integers(n, size=(N_BOOT, n))
        for (method, alpha), item in data.items():
            values = item.to_numpy()
            lo, hi = np.quantile(values[counts].mean(axis=1), [0.025, 0.975])
            rows.append(dict(dataset=dataset, method=method, alpha=alpha, n_people=n,
                             n_maps=10, mean=values.mean(), lower=lo, upper=hi))
    summary = pd.DataFrame(rows)
    check = summary.merge(fixed, on=["dataset", "method", "alpha"], validate="one_to_one")
    np.testing.assert_allclose(check["mean"], check.repeat_r2, rtol=0, atol=1e-12)
    expected = choices.groupby(["dataset", "method", "target_id"]).repeat_r2.mean()
    expected = expected.groupby(["dataset", "method"]).mean()
    tuned_means = tuned.set_index(["dataset", "method"])["mean"].sort_index()
    np.testing.assert_allclose(tuned_means, expected.loc[tuned_means.index], rtol=0, atol=1e-12)
    return summary, tuned


def worked_example(source):
    diag = read_table(source, "results/matched-penalty-diagnostic/participant_map.csv")
    beijing = diag[diag.dataset.eq("beijing")]
    participants = sorted(beijing.target_id.unique())
    assert len(participants) == 57
    chosen = participants[len(participants) // 2]
    # Choose by ID and design alone: middle sorted ID, reference map and lower common penalty.
    keep = beijing.target_id.eq(chosen) & beijing.map_key.eq(10) & beijing.alpha.eq(1)
    pair = beijing[keep].set_index("method").loc[list(METHODS)].reset_index()
    assert len(pair) == 3 and pair.source_r2.nunique() == 1
    np.testing.assert_allclose(pair[TERMS].sum(axis=1), pair.total, rtol=0, atol=1e-12)
    np.testing.assert_allclose(pair.source_r2 - pair.repeat_r2, pair.total, rtol=0, atol=1e-12)
    return pair[["dataset", "target_id", "map_key", "alpha", "method", "source_r2",
                 "repeat_r2", *TERMS, "total"]]


def make_figure(summary, tuned, output, datasets, suffix):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": 0.65, "xtick.major.width": 0.65,
                         "ytick.major.width": 0.65})
    if len(datasets) == 4:
        fig = plt.figure(figsize=(7.2, 7.1))
        grid = fig.add_gridspec(2, 2, left=.13, right=.99, bottom=.086, top=.91,
                               wspace=.16, hspace=.38)
        pairs = []
        for slot in grid:
            rows = slot.subgridspec(2, 1, height_ratios=[2.25, 1], hspace=.19)
            detail = fig.add_subplot(rows[0])
            pairs.append((detail, fig.add_subplot(rows[1], sharex=detail)))
        axes = np.array(pairs).T
        left_panels = [0, 2]
    else:
        fig, axes = plt.subplots(2, 3, figsize=(8.25, 4.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2.25, 1]})
        fig.subplots_adjust(left=.100, right=.992, bottom=.17, top=.80, wspace=.14, hspace=.22)
        left_panels = [0]
    positions = np.log10(PENALTIES)
    tuned_pos = 2.04
    offsets = [-.090, 0, .090]
    for col, (dataset, (name, n)) in enumerate(datasets.items()):
        upper, overview = axes[:, col]
        upper.set_title(f"{name}  (n = {n})", fontsize=9, loc="left", pad=7)
        for ax in (upper, overview):
            ax.axhline(0, lw=.65, color="#979797", zorder=1)
            ax.axvline(1.72, lw=.65, color="#c1c1c1", zorder=1)
            ax.grid(axis="y", color="#e8e8e8", lw=.5, zorder=0)
            ax.set_axisbelow(True)
            ax.set_xlim(-1.10, 2.23)
            ax.tick_params(axis="both", labelsize=7.4, length=3)
            if col not in left_panels:
                ax.tick_params(labelleft=False)
        upper.set_ylim(-.059, .29)
        upper.set_yticks([0, .1, .2])
        overview.set_ylim(-1.18, .31)
        overview.set_yticks([-1, -.5, 0])
        upper.tick_params(axis="x", bottom=False, labelbottom=False)
        overview.set_xticks([*positions, tuned_pos],
                            labels=["0.1", "0.3", "1", "3", "10", "30", "Tuned"])
        for method_i, (method, (_, color, marker, line)) in enumerate(METHODS.items()):
            d = summary[summary.dataset.eq(dataset) & summary.method.eq(method)].sort_values("alpha")
            independent = tuned[tuned.dataset.eq(dataset) & tuned.method.eq(method)].iloc[0]
            for ax in (upper, overview):
                ax.plot(positions, d["mean"], color=color, ls=line, marker=marker, lw=1.25,
                        markeredgecolor="white", mew=.4, ms=3.7, zorder=4)
                x = tuned_pos + offsets[method_i]
                ax.plot(x, independent["mean"], color=color, ls="none", marker=marker,
                        markeredgecolor="white", mew=.4, ms=3.7, zorder=4)
            upper.vlines(x, independent.lower, independent.upper, color=color, lw=.85, zorder=3)
    for left_col in left_panels:
        axes[0, left_col].set_ylabel("Mean repeat $R^2$\n(detail)")
        axes[1, left_col].set_ylabel("Mean repeat $R^2$\n(full range)")
    fig.text(.536, .035, "Relative ridge penalty", ha="center", fontsize=9)
    handles = [Line2D([], [], color=c, ls=ls, lw=1.4, marker=m, ms=4,
                      label=label) for label, c, m, ls in METHODS.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .99),
               ncol=3, frameon=False, handlelength=2.0, columnspacing=2.8)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"recall_by_penalty{suffix}.{ext}", dpi=330,
                    metadata={"Creator": "Matplotlib"} if ext == "pdf" else None)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Project root, supplementary code ZIP, or submission ZIP")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--hangzhou", type=Path, help="Directory with external HNU1 scores")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    datasets = DATASETS.copy()
    suffix = ""
    if args.hangzhou:
        datasets["hangzhou"] = ("Hangzhou", 30)
        suffix = "_external"
    summary, tuned = summarize(args.source, args.hangzhou, datasets)
    summary.to_csv(args.output / f"fixed_penalty_recall{suffix}.csv", index=False)
    tuned.to_csv(args.output / f"selected_penalty_recall{suffix}.csv", index=False)
    worked_example(args.source).to_csv(args.output / "participant_example.csv", index=False)
    make_figure(summary, tuned, args.output, datasets, suffix)


if __name__ == "__main__":
    main()
