"""Paired depth profiles on the two original galleries."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from experiments.relation_origin.verify import DIR, SPLITS, read


def plot():
    ink, muted = "#132e3b", "#415b66"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"axes.edgecolor":"white",
                     "axes.labelcolor":muted,"xtick.color":muted,"ytick.color":muted,
                     "axes.axisbelow":True,"font.size":10,"xtick.major.size":0,"ytick.major.size":0})
    fig = plt.figure(figsize=(13,6.7),facecolor="white")
    fig.text(.061,.92,"Photo cần thêm độ sâu để khớp với bố cục ban đầu của sketch",weight="bold",fontsize=18)
    fig.text(.061,.859,"Tỷ lệ tìm đúng ảnh mẫu trong top 10 toàn bộ gallery (%)   /   Chỉ dùng quan hệ không gian giữa 49 patch",
             fontsize=11,color=muted)
    colors = ("#00766f","#bd542c","#5c63a0")
    labels = ("Sketch đầu vào × photo ở block k","Sketch ở block k × photo đầu vào","Cả hai ở block k")
    x = np.arange(13)
    for i,s in enumerate(SPLITS[:2]):
        ax = fig.add_axes([.075+i*.49,.24,.395,.44])
        stats, meta = read(DIR/f"profile-{s}.json"),read(DIR/f"origins-{s}.json")
        arrays = [[stats["results"][f"{name}_layer{k:02}"]["hits"] for k in x] for name in ("drawing","photo")]
        arrays.append([meta["results"][f"layer{k:02}"]["full"] for k in x])
        ax.grid(axis="y",color="#dce3e8")
        ax.axvline(8,color="#adc1c6",lw=1.2,ls="--")
        for j,counts in enumerate(arrays):
            y = 100*np.array(counts)/stats["queries"]
            ax.plot(x,y,lw=2.4,marker=("o","^","s")[j],color=colors[j],ms=5,markeredgecolor="white",markeredgewidth=.5)
            ax.text(8,y[8]+.28,f"{y[8]:.2f}".replace(".",","),ha="center",color=colors[j],fontsize=10,weight="bold",
                    bbox=dict(facecolor="white",edgecolor="white",pad=.6,alpha=.94))
        ax.set_xticks(x)
        ax.set_yticks(range(7))
        ax.set_xlim(-.2,12.3)
        ax.set_ylim(0,6.5)
        ax.set_title(f"Ext-{i+1}    /    "+f"{stats['queries']:,} sketch   ·   {stats['photos']:,} photo".replace(",","."),
                     loc="left",fontsize=11.5,weight="bold",pad=13)
        ax.set_xlabel("Block k",labelpad=9)
    handles = [Line2D([],[],color=colors[j],marker=("o","^","s")[j],lw=2.4,label=label)
               for j,label in enumerate(labels)]
    fig.legend(handles=handles,frameon=False,loc="lower left",bbox_to_anchor=(.054,.74),ncol=3,columnspacing=3.3)
    fig.text(.061,.077,"Đầu vào dùng một tỷ phần h cho mỗi patch. Block 0 dùng toàn bộ vector patch sau ln_pre. Vạch đứt đánh dấu block 8.",
             fontsize=10,color=muted)
    fig.savefig(DIR.parent/"depth.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    plot()
