"""Plot paired ten-map participant outcomes for the two NKI tractography pipelines."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


def plot(data, out):
    scores = pd.read_csv(data).set_index(["target_id","pipeline","method"],verify_integrity=True)
    loss = scores.xs("unaligned",level="method").total.unstack("pipeline")
    gain = (scores.xs("parcel",level="method").repeat_r2
            - scores.xs("coral",level="method").repeat_r2).unstack("pipeline")
    pd.testing.assert_index_equal(loss.index,gain.index)
    assert len(loss) == 25 and len(scores) == 150
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelsize":9,
                         "axes.titlesize":9.3,"axes.linewidth":.7,"pdf.fonttype":42})
    fig, axes = plt.subplots(1,2,figsize=(6.65,3.15),layout="constrained")
    for ax, table, title in zip(axes, [loss,gain], ["(a)  Unaligned recall loss", "(b)  Parcel minus CORAL recall"]):
        values = table[["deterministic","probabilistic"]].to_numpy()
        low,high = min(0.,values.min()),values.max()
        margin = .075*(high-low)
        limits = (low-margin,high+margin)
        ax.set(xlim=limits,ylim=limits,aspect="equal",xlabel="Deterministic tractography (R²)",
               ylabel="Probabilistic tractography (R²)")
        ticks = MaxNLocator(nbins=5).tick_values(*limits)
        ticks = ticks[(ticks>=limits[0]) & (ticks<=limits[1])]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.plot(limits, limits, color="#596970", linewidth=.85, linestyle="--", zorder=1)
        ax.set_axisbelow(True)
        ax.grid(color="#e2e6e8",linewidth=.55)
        ax.scatter(values[:,0], values[:,1], s=27, color="#006a91", alpha=.85,
                   edgecolors="white", linewidths=.45, zorder=3)
        ax.set_title(title,loc="left",fontweight="bold",pad=8)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(width=.7,length=3)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out/"paired_pipeline.pdf")
    fig.savefig(out/"paired_pipeline.png", dpi=450)
    plt.close(fig)


if __name__ == "__main__":
    results = Path(__file__).resolve().parents[1]/"results/nki-paired-pipelines"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=results/"participant_mean.csv")
    parser.add_argument("--out",type=Path,default=results)
    args=parser.parse_args()
    plot(args.data,args.out)
