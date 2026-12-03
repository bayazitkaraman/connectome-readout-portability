"""Plot four loss contributions before alignment and the CORAL-minus-parcel contrast."""

import argparse
from pathlib import Path

from plot_jnm_portability import GRID, INK, intervals
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parents[1] / "results" / "matched-penalty-diagnostic"
STYLES = {
    "nki_deterministic": ("NKI deterministic", "#006a91", "o", 25),
    "nki_probabilistic": ("NKI probabilistic", "#695197", "s", 25),
    "beijing": ("Beijing", "#b64d11", "^", 57),
}
TERMS = {
    "overall": "Overall displacement",
    "regional": "Regional magnitude",
    "joint": "Joint changes",
    "cross": "Source-error alignment",
    "total": "Total",
}


def plot(summary):
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.15), sharey="row", sharex="row")
    fig.subplots_adjust(left=.207, right=.978, bottom=.095, top=.86, hspace=.56, wspace=.16)
    for row, comparison in enumerate(("unaligned", "coral_minus_parcel")):
        terms = list(TERMS)[:4] if comparison == "unaligned" else list(TERMS)
        metrics = [name + "_share_pct" for name in terms] if row == 0 else terms
        positions = np.arange(len(terms), dtype=float)
        if row == 1:
            positions[-1] += .24
        frame = summary.loc[summary.comparison.eq(comparison) & summary.metric.isin(metrics)]
        left = min(0, frame.lower.min())
        right = max(0, frame.upper.max())
        margin = .055 * (right-left)
        ticks = MaxNLocator(nbins=5).tick_values(left-margin, right+margin)
        for col, alpha in enumerate((1, 10)):
            ax = axes[row, col]
            ax.set_xticks(ticks[ticks >= left-margin])
            ax.set_xlim(left-margin, ticks[-1] + .20*margin)
            ax.set_ylim(positions[-1]+.62, -.60)
            ax.set_yticks(positions, labels=[TERMS[name] for name in terms])
            ax.tick_params(axis="y", length=0, pad=5)
            ax.tick_params(axis="x", length=3, pad=3)
            ax.spines[["left", "right", "top"]].set_visible(False)
            if row == 1:
                ax.axhspan(positions[-1]-.56, positions[-1]+.62, color="#f0f3f4", zorder=0)
                if col == 0:
                    ax.get_yticklabels()[-1].set_fontweight("bold")
            ax.set_axisbelow(True)
            ax.grid(axis="x", color=GRID, lw=.6)
            ax.axvline(0, color="#626d73", lw=.85, zorder=1)
            description = "Unaligned loss" if row == 0 else "CORAL minus parcel loss"
            panel = chr(ord("a") + row*2 + col)
            ax.set_title(f"({panel})  {description}, α = {alpha}", loc="left",
                         color=INK, fontsize=9.2, fontweight="bold", pad=7)
            for (dataset, style), offset in zip(STYLES.items(), [-.23, 0, .23]):
                points = frame.loc[frame.dataset.eq(dataset) & frame.alpha.eq(alpha)].set_index("metric")
                if set(points.index) != set(metrics) or not points.index.is_unique:
                    raise ValueError(f"Incomplete or repeated metrics for {dataset}, {alpha}, {comparison}")
                points = points.loc[metrics]
                if not points.n_people.eq(style[3]).all():
                    raise ValueError(f"Unexpected participant count for {dataset}, {alpha}")
                intervals(ax, positions + offset, points["mean"], points.lower, points.upper,
                          style, horizontal=True)
            ax.set_xlabel("Share of mean unaligned loss (%)" if row == 0 else "Difference in contribution (R²)")
    handles = [Line2D([], [], marker=marker, color=color, linestyle="none", markersize=5.8,
                      label=f"{name} (n = {n})") for name, color, marker, n in STYLES.values()]
    fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(.52, .992),
               frameon=False, handletextpad=.2, columnspacing=1.15)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    fig = plot(pd.read_csv(args.results / "summary.csv"))
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "matched_penalty.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(args.out / "matched_penalty.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
