"""Create the plot and participant-level summaries for the Beijing candidate."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker


def main(folder):
    rows = pd.read_csv(folder/"choices.csv", dtype={"target_id":str})
    profiles = rows.groupby(["target_id","procedure"]).fresh_repeat_r2.mean().unstack()
    profiles = profiles.subtract(profiles.parcel, axis=0)
    profiles.to_csv(folder/"participant_contrasts.csv")
    stats = pd.DataFrame({
        "number_higher":(profiles>0).sum(), "number_lower":(profiles<0).sum(),
        "median_difference":profiles.median(), "minimum_difference":profiles.min(),
        "maximum_difference":profiles.max(),
    })
    stats.to_csv(folder/"participant_summary.csv")
    cells = pd.read_csv(folder/"fixed_cells.csv")
    estimates = pd.read_csv(folder/"estimates.csv").query("type=='minus_parcel' and metric=='fresh_repeat_r2'").set_index("procedure")
    fig, axes = plt.subplots(1,2,figsize=(8.4,3.3), layout="constrained")
    ax, contrast = axes
    plt.rcParams["pdf.fonttype"]=42
    colors = ["#16716e","#885397","#af651f"]
    for gamma, label, color in zip((.001,.01,.1),("0.1%","1%","10%"),colors):
        part=cells[(cells.method==f"coral_{gamma}") & cells.alpha.between(.00029,.3)]
        ax.plot(part.alpha,part.fresh_repeat_r2,"o-",label=label,ms=4,color=color)
        if gamma == .1:
            lowest = part.iloc[0]
            ax.annotate(f"{lowest.fresh_repeat_r2:.3f}",xy=(lowest.alpha,.136),
                        xytext=(lowest.alpha,.151),ha="left",fontsize=7,color=color,
                        arrowprops=dict(arrowstyle="-|>",color=color,lw=.9))
    ax.set_xscale("log")
    ax.set_ylim(.135,.30)
    ax.set_xticks([.0003,.001,.01,.1,.3], ["0.0003","0.001","0.01","0.1","0.3"])
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel("Fixed relative ridge penalty")
    ax.set_ylabel("Mean repeat recall (R²)")
    ax.set_title("A   CORAL around the recall peaks",loc="left",fontsize=10)
    ax.legend(title="Covariance shrinkage",frameon=False,fontsize=8,title_fontsize=8)
    names=["coral_0.01_original_grid","coral_0.001","coral_0.01","coral_0.1","coral_joint"]
    labels=["1%, original grid","0.1%, wider grid","1%, wider grid","10%, wider grid","Joint selection"]
    for i, (name, color) in enumerate(zip(names,["#6d7076",*colors,"#253951"])):
        r=estimates.loc[name]
        contrast.errorbar(r["mean"],i,xerr=[[r["mean"]-r.lower],[r.upper-r["mean"]]],fmt="o",
                          color=color,capsize=3,ms=5,lw=1.5)
    contrast.axvline(0,linewidth=.8,color="0.50")
    contrast.set_yticks(range(len(names)),labels)
    contrast.invert_yaxis()
    contrast.set_xlabel("CORAL minus parcel recall (R²)")
    contrast.set_title("B   Performance after donor validation",loc="left",fontsize=10)
    for axis in axes:
        axis.spines[["top","right"]].set_visible(False)
        axis.tick_params(labelsize=8)
    fig.savefig(folder/"beijing_light_grid.pdf",bbox_inches="tight")
    fig.savefig(folder/"beijing_light_grid.png",bbox_inches="tight",dpi=180)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent)
    main(p.parse_args().output)
