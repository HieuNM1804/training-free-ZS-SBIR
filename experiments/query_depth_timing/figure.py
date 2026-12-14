"""Where the query entering final attention changes visual retrieval."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from experiments.query_depth_timing.verify import DIR,SPLITS,read


def plot():
    ink,muted = "#132e3b","#415b66"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"axes.edgecolor":"white",
                         "axes.labelcolor":muted,"xtick.color":muted,"ytick.color":muted,
                         "axes.axisbelow":True,"font.size":10,"xtick.major.size":0,"ytick.major.size":0})
    fig = plt.figure(figsize=(13,6.4),facecolor="white")
    fig.text(.058,.912,"mAP ảnh–ảnh giảm khi dùng CLS sau các MLP cuối để đọc patch",weight="bold",fontsize=18)
    fig.text(.058,.853,"Mỗi điểm thay riêng query của block 12. Mọi key và value luôn lấy từ cùng luồng CLIP gốc.",
             fontsize=11,color=muted)
    colors = ("#00766f","#c65022")
    labels = ("CLS của từng ảnh","Query trung bình tại cùng vị trí trên 4.096 photo seen")
    x = np.arange(23)/2
    for i,s in enumerate(SPLITS[:2]):
        ax = fig.add_axes([.073+i*.49,.244,.407,.44])
        meta = read(DIR/f"timing-{s}.json")
        ax.axvspan(9.5,10,color="#eef2f5")
        ax.axvspan(10.5,11,color="#eef2f5")
        ax.grid(axis="y",color="#dce3e8")
        for j,tag in enumerate(("individual","mean")):
            y = [meta["results"][f"{k}_{tag}"]["ap_p"][0] for k in meta["times"]]
            ax.plot(x,y,lw=2.2,marker=("o","s")[j],color=colors[j],ms=5,markeredgecolor="white",markeredgewidth=.5)
            if j==0:
                for t,dy in ((0,.25),(22,-.38)):
                    ax.text(x[t],y[t]+dy,f"{y[t]:.2f}".replace(".",","),ha="center",color=colors[j],weight="bold")
        ax.set_xticks(range(12))
        ax.set_yticks(range(65,71))
        ax.set_xlim(-.35,11.5)
        ax.set_ylim(64.95,70.12)
        metric = ("all","200")[i]
        ax.set_title(f"Ext-{i+1}    /    mAP@{metric} (%)    ·    {meta['pilot']} sketch",loc="left",
                     fontsize=11.5,weight="bold",pad=13)
        ax.set_xlabel("Vị trí của CLS theo block",labelpad=9)
    handles = [Line2D([],[],color=colors[j],marker=("o","s")[j],lw=2.4,label=label)
               for j,label in enumerate(labels)]
    fig.legend(handles=handles,frameon=False,loc="lower left",bbox_to_anchor=(.05,.742),ncol=2,columnspacing=3)
    fig.text(.058,.075,"0 là CLS đầu vào. Điểm giữa hai số ứng với sau attention, số nguyên ứng với sau MLP. Dải xám đánh dấu MLP 10 và 11.",
             fontsize=10,color=muted)
    fig.savefig(DIR.parent/"timing.png",dpi=138)
    plt.close(fig)


if __name__=="__main__":
    plot()
