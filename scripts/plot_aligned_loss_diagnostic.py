"""Plot the signed four-part loss and the paired effects of parcel and covariance alignment."""
import argparse
from pathlib import Path

from plot_jnm_portability import COHORTS, GRID, INK, intervals
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]/"results/aligned-loss-diagnostic"
TERMS = ["overall","regional","joint","cross","total"]
LABELS = ["Overall displacement","Regional magnitude","Joint changes","Source-error alignment","Total"]
PANELS = [
    ("unaligned","Loss before alignment","Contribution to recall loss (R²)"),
    ("unaligned_minus_parcel","Gain from parcel alignment","Unaligned minus parcel loss (R²)"),
    ("unaligned_minus_coral","Gain from CORAL","Unaligned minus CORAL loss (R²)"),
    ("coral_minus_parcel","Additional loss under CORAL","CORAL minus parcel loss (R²)"),
]


def plot(frame):
    fig, axes = plt.subplots(2,2,figsize=(7.38,5.7),sharey=True,
                             gridspec_kw={"wspace":.23,"hspace":.56})
    fig.subplots_adjust(left=.207,right=.98,bottom=.098,top=.85)
    groups=[frame.loc[frame.comparison == comp] for comp,*_ in PANELS]
    overall_limits=[(group.lower.min(),group.upper.max()) for group in groups]
    low=min(overall_limits[i][0] for i in [1,2])
    high=max(overall_limits[i][1] for i in [1,2])
    overall_limits[1]=overall_limits[2]=(low,high)
    positions=np.array([0,1,2,3,4.45])
    for i,(ax,(_,title,xlabel),group,limits) in enumerate(zip(axes.flat,PANELS,groups,overall_limits)):
        ax.set_title(f"({chr(ord('a')+i)})  {title}",loc="left",fontweight="bold",fontsize=9.3,pad=9)
        ax.set_axisbelow(True)
        ax.axhspan(3.93,4.95,color="#f0f3f4",zorder=0)
        ax.grid(axis="x",color=GRID,lw=.6)
        ax.axvline(0,color="#55636a",lw=.8,zorder=1)
        for cohort,style in COHORTS.items():
            part=group.loc[group.cohort==cohort].set_index("term").loc[TERMS]
            assert len(part)==5
            y=positions+(-.12 if cohort=="nki" else .12)
            intervals(ax,y,part["mean"],part.lower,part.upper,style,horizontal=True)
        x0,x1=min(0,limits[0]),max(0,limits[1])
        margin=(x1-x0)*.065
        ax.set_xlim(x0-margin,x1+margin)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_ylim(4.98,-.52)
        ax.set_yticks(positions,LABELS)
        ax.tick_params(axis="y",length=0,pad=5)
        ax.tick_params(axis="x",length=3)
        if i%2==0:
            ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.set_xlabel(xlabel,fontsize=8.5)
        ax.spines[["left","right","top"]].set_visible(False)
    handles=[Line2D([],[],marker=marker,color=color,ls="none",markersize=6,
                    label=f"{name} (n = {n})") for name,color,marker,n in COHORTS.values()]
    fig.legend(handles=handles,ncol=2,loc="upper center",bbox_to_anchor=(.59,.982),
               frameon=False,handletextpad=.22,columnspacing=1.3)
    return fig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,default=OUT)
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    fig=plot(pd.read_csv(args.results/"summary.csv"))
    fig.savefig(args.out/"diagnostic_alignment.pdf",metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(args.out/"diagnostic_alignment.png",dpi=600)
    plt.close(fig)


if __name__=="__main__":
    main()

