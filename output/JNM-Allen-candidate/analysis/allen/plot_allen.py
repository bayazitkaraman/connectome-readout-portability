"""Plot held-out decoding at three fixed penalties and the across-/within-session diagnostic."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
PENALTIES = (1., 10., 30.)
TERMS = ("overall", "regional", "joint", "source_error", "total_loss")
TERM_NAMES = ("Overall size", "Cell magnitudes", "Joint changes", "Source error", "Total loss")
STYLES = {
    "source": ("Source", "#55545A", "s"),
    "unaligned": ("Repeat unaligned", "#264A75", "o"),
    "parcel": ("Per-cell rescaling", "#077F75", "^"),
    "coral": ("CORAL", "#AF551E", "D"),
    "within": ("Within source", "#622A74", "x"),
}


def plot_fixed(estimates_path, trial_path, destination):
    estimates = pd.read_csv(estimates_path)
    estimates = estimates.loc[estimates["mode"] == "fixed"].set_index(["alpha", "method", "metric"])
    within = pd.read_csv(trial_path).query("alpha == 1 and comparison == 'within_source'").set_index("term")
    columns = ["mean", "lower", "upper"]
    plt.rcParams.update({"font.size": 9.0, "axes.labelsize": 9.5, "axes.titlesize": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.45, 3.75),
                                      gridspec_kw={"width_ratios": [1.02, 1.14]})
    fig.subplots_adjust(left=.092, right=.98, bottom=.24, top=.88, wspace=.60)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=3, labelsize=8.5)
        ax.set_axisbelow(True)
    x = np.arange(len(PENALTIES))
    for key, offset in zip(("source", "unaligned", "parcel", "coral"), (-.135, -.045, .045, .135)):
        label, color, marker = STYLES[key]
        method, metric = ("unaligned","source_r2") if key == "source" else (key,"repeat_r2")
        means, low, high = estimates.loc[[(a, method, metric) for a in PENALTIES], columns].to_numpy().T
        left.errorbar(x+offset, means, yerr=[means-low, high-means], fmt=marker,
                      ls="--" if key=="source" else "-", color=color, mfc="white" if key=="source" else color,
                      lw=.85, elinewidth=.85, capsize=2, ms=4.5, label=label)
    left.set_xticks(x, [str(int(a)) for a in PENALTIES])
    left.set_xlim(-.32, 2.30)
    left.axhline(0, color="#75787D", lw=.8, ls=":")
    left.grid(axis="y", color="#E2E5E9", lw=.6)
    left.set_xlabel("Common ridge penalty (α)")
    left.set_ylabel("Held-out frame intensity $R^2$")
    left.set_title("(a) Frozen decoder across sessions", loc="left", pad=9)
    right.axvline(0, color="#75787D", lw=.8, ls=":")
    y = np.arange(len(TERMS))
    for key, offset in zip(("within","unaligned","parcel","coral"), (-.27,-.09,.09,.27)):
        label, color, marker = STYLES[key]
        if key == "within":
            means, low, high = within.loc[list(TERMS), columns].to_numpy().T
        else:
            means, low, high = estimates.loc[[(1., key, t) for t in TERMS], columns].to_numpy().T
        right.errorbar(means, y+offset, xerr=[means-low,high-means], fmt=marker, ms=4.1,
                       mfc="white" if key=="within" else color, color=color, elinewidth=.95, capsize=1.8)
        np.testing.assert_allclose(means[:4].sum(), means[4], atol=1e-12)
    right.set_yticks(y, TERM_NAMES)
    right.set_ylim(4.46,-.46)
    right.axhline(3.52, color="#D9DCE1", lw=.6)
    right.set_xlabel("Signed loss in $R^2$")
    right.set_title("(b) Loss components at α = 1", loc="left", pad=9)
    handles = [Line2D([], [], marker=marker, color=color,
                      mfc="white" if key in ("within","source") else color,
                      ls="none", label=label, markersize=5)
               for key, (label,color,marker) in STYLES.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.01), ncol=5, frameon=False,
               columnspacing=.88, handletextpad=.25, handlelength=.95, fontsize=8)
    destination.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf","png"):
        fig.savefig(destination/f"allen_recorded.{ext}", dpi=300, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimates",type=Path,default=HERE/"results"/"estimates.csv")
    parser.add_argument("--trial-reference",type=Path,default=HERE/"results"/"trial_reference.csv")
    parser.add_argument("--output",type=Path,default=HERE)
    args = parser.parse_args()
    plot_fixed(args.estimates, args.trial_reference, args.output)
