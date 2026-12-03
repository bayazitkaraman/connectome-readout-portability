"""Plot matched-noise error and unlabeled alignment across ten native input maps."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


STUDY = Path(__file__).resolve().parents[1]
COHORTS = {"nki": ("NKI", "#006a91", "o", 25), "bnu1": ("Beijing", "#b64d11", "^", 57)}
INK = "#202d33"
GRID = "#d4dadd"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.linewidth": .65, "axes.edgecolor": "#7d898e", "axes.unicode_minus": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
})


def panel(ax, letter, title):
    ax.text(0, 1.06, f"({letter})  {title}", transform=ax.transAxes, va="bottom",
            ha="left", fontsize=9.2, fontweight="bold")
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(length=3, width=.65, pad=3)
    ax.set_axisbelow(True)


def intervals(ax, coordinates, mean, lower, upper, style, horizontal=False):
    _, color, marker, _ = style
    center = np.atleast_1d(mean)
    error = np.vstack([center - np.asarray(lower), np.asarray(upper) - center])
    if horizontal:
        args = (center, coordinates)
        whiskers = {"xerr": error}
    else:
        args = (coordinates, center)
        whiskers = {"yerr": error}
    ax.errorbar(*args, **whiskers, fmt=marker, markersize=5.4, color=color, ecolor=color,
                zorder=3, elinewidth=1.05, capsize=2.6, markeredgecolor="white",
                markeredgewidth=.5, linestyle="none")


def legend(fig):
    handles = [Line2D([], [], color=color, marker=marker, linestyle="none", markersize=5.8,
                      label=f"{name} (n = {n})") for name, color, marker, n in COHORTS.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .997),
               frameon=False, handletextpad=.25, columnspacing=1.5, ncol=2)


def number_labels(ax, x_label, y_label):
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(color=GRID, lw=.5)


def identity_scatter(ax, people, x_name, y_name):
    for cohort, (_, color, marker, _) in COHORTS.items():
        rows = people.loc[people.cohort.eq(cohort)]
        ax.scatter(rows[x_name], rows[y_name], s=26, marker=marker, facecolor=color,
                   edgecolor="white", linewidth=.4, alpha=.8, zorder=3)
    limits = np.array([people[[x_name, y_name]].min().min(), people[[x_name, y_name]].max().max()])
    margin = (limits[1] - limits[0]) * .07
    limits += [-margin, margin]
    ax.plot(limits, limits, lw=.9, ls=(0, (3.5, 2.5)), color=INK)
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal")


def noise_figure(results):
    frame = pd.read_csv(results / "regional-noise/participant_map.csv")
    share = pd.read_csv(results / "regional-noise/summary.csv")
    errors = pd.read_csv(results / "jnm-errors/participants.csv")
    fig = plt.figure(figsize=(7.05, 5.9))
    a = fig.add_axes([.122, .62, .827, .265])
    b = fig.add_axes([.223, .122, .248, .320])
    c = fig.add_axes([.65, .115, .283, .327])
    panel(a, "a", "Frozen recall on the source graph and after perturbation")
    panel(b, "b", "Excess loss by component")
    panel(c, "c", "Individual absolute error")
    legend(fig)
    keys = ["source_r2", "isotropic_r2", "regional_r2", "spatial_r2", "repeat_r2"]
    labels = ["Source", "Isotropic\nnoise", "Regional\nnoise", "Spatially matched\nnoise", "Measured\nrepeat"]
    for name, loss in zip(keys[1:], ["isotropic_loss", "diagonal_loss", "spatial_loss", "repeat_loss"]):
        frame[name] = frame.source_r2 - frame[loss]
    pieces = ["diagonal_minus_isotropic", "spatial_minus_diagonal", "repeat_minus_spatial"]
    for cohort, style in COHORTS.items():
        offset = -.095 if cohort == "nki" else .095
        rows = frame.loc[frame.cohort.eq(cohort)]
        mat = rows.groupby("target_id", sort=True)[keys].mean().to_numpy()
        draws = np.random.default_rng(20261120).integers(len(mat), size=(10_000, len(mat)))
        mean = mat.mean(axis=0)
        lo, hi = np.quantile(mat[draws].mean(axis=1), [.025, .975], axis=0)
        intervals(a, np.arange(len(keys)) + offset, mean, lo, hi, style)
        take = share.loc[share.cohort.eq(cohort) & share.maps.eq("ten_maps")].set_index("metric")
        share_rows = take.loc[[p + "_share_of_excess_pct" for p in pieces]]
        np.testing.assert_allclose(share_rows.estimate.sum(), 100)
        intervals(b, np.arange(3) + offset, share_rows.estimate, share_rows.lower, share_rows.upper,
                  style, horizontal=True)
    a.set_xticks(range(len(labels)), labels)
    a.set_xlim(-.46, len(labels) - .54)
    a.set_ylim(0, .23)
    a.set_yticks([0, .05, .10, .15, .20], ["0", "0.05", "0.10", "0.15", "0.20"])
    a.set_ylabel("Mean recall (R²)")
    a.grid(axis="y", color=GRID, lw=.5)
    b.set_yticks(range(3), ["Regional\nvariance", "Cross-region\nsecond moments", "Alignment with\nsource error"])
    b.set_ylim(2.5, -.5)
    b.set_xlim(0, 65)
    b.set_xticks([0, 20, 40, 60])
    b.set_xlabel("Share of excess loss (%)")
    b.grid(axis="x", color=GRID, lw=.5)
    identity_scatter(c, errors, "isotropic_abs_error", "regional_abs_error")
    number_labels(c, "Isotropic error (R²)", "Regional error (R²)")
    return fig


def alignment_figure(results, *, coral=False):
    folder = "coral-ten-maps" if coral else "alignment-ten-maps"
    frame = pd.read_csv(results / folder / "participant_map.csv")
    selected = pd.read_csv(results / folder / "summary.csv")
    if coral:
        frame = frame.loc[frame.shrinkage.eq(0.01)]
        selected = selected.loc[selected.shrinkage.eq(0.01)]
        reference, method, difference = "parcel_r2", "coral_r2", "coral_minus_parcel"
        x_label, y_label, gain_label = "Parcel-aligned repeat R²", "CORAL repeat R²", "CORAL minus parcel R²"
    else:
        reference, method, difference = "untouched_r2", "aligned_r2", "delta_r2"
        x_label, y_label, gain_label = "Frozen repeat R²", "Aligned repeat R²", "Aligned minus frozen R²"
    fig = plt.figure(figsize=(7.05, 5.6))
    a = fig.add_axes([.123, .625, .832, .245])
    b = fig.add_axes([.105, .119, .349, .326])
    c = fig.add_axes([.579, .119, .349, .326])
    panel(a, "a", "Change in repeat recall across input maps")
    legend(fig)
    keys = list(range(10, 20))
    pooled_position = len(keys) + .7
    a.axvspan(pooled_position - .55, pooled_position + .55, color="#edf1f3", zorder=0)
    a.axhline(0, color=INK, lw=.85)
    people = frame.groupby(["cohort", "target_id"], as_index=False)[[reference, method]].mean()
    for cohort, style in COHORTS.items():
        rows = selected.loc[selected.cohort.eq(cohort)].set_index("setting")
        order = [f"map_{k}" for k in keys] + ["ten_maps"]
        plotted = rows.loc[order]
        xy = np.r_[np.arange(len(keys)), pooled_position] + (-.11 if cohort == "nki" else .11)
        intervals(a, xy, plotted[difference], plotted[difference + "_low"], plotted[difference + "_high"], style)
        block = people.loc[people.cohort.eq(cohort)]
        np.testing.assert_allclose((block[method] - block[reference]).mean(),
                                   rows.loc["ten_maps", difference], atol=1e-12)
    a.set_xticks([*range(len(keys)), pooled_position], [*[str(k) for k in keys], "Ten-map\nmean"])
    a.set_xlim(-.55, pooled_position + .65)
    a.grid(axis="y", color=GRID, lw=.5)
    a.set_ylabel(gain_label)
    a.set_xlabel("Input map (10 = reference)")
    # Common scales allow both cohorts to be read against the same identity line.
    limits = np.array([people[[reference, method]].min().min(),
                       people[[reference, method]].max().max()])
    margin = .07 * (limits[1] - limits[0])
    limits += [-margin, margin]
    for ax, letter, (cohort, (name, color, marker, n)) in zip([b, c], "bc", COHORTS.items()):
        panel(ax, letter, f"{name} participants")
        rows = people.loc[people.cohort.eq(cohort)]
        assert len(rows) == n
        ax.scatter(rows[reference], rows[method], c=color, marker=marker, s=25,
                   edgecolors="white", linewidth=.4, zorder=3, alpha=.85)
        ax.plot(limits, limits, lw=.9, ls=(0,(3.5,2.5)), color=INK)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_aspect("equal")
        number_labels(ax, x_label, y_label)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=STUDY / "results")
    parser.add_argument("--out", type=Path, default=STUDY / "results/jnm-figures")
    parser.add_argument("--figure", choices=["noise", "alignment", "both", "coral"], default="both")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.figure == "coral":
        fig = alignment_figure(args.results, coral=True)
        fig.savefig(args.out / "coral_alignment.pdf")
        fig.savefig(args.out / "coral_alignment.png", dpi=600)
        plt.close(fig)
        return
    for key, filename, build in [("noise", "noise_decomposition", noise_figure),
                                 ("alignment", "alignment_maps", alignment_figure)]:
        if args.figure in ("both", key):
            fig = build(args.results)
            fig.savefig(args.out / f"{filename}.pdf")
            fig.savefig(args.out / f"{filename}.png", dpi=600)
            plt.close(fig)


if __name__ == "__main__":
    main()
