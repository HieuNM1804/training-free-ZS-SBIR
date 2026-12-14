"""Display class bootstrap intervals for both the total gain and the incremental contrasts."""

import csv

import matplotlib.pyplot as plt
import numpy as np

from experiments.static_patch_read.verify import DIR,SPLITS


def vi(x):
    return f"{x:+.3f}".replace(".",",").replace("-","−")


def plot():
    with (DIR.parent/"comparison.csv").open(encoding="utf8") as f:
        db = {(r["split"],r["method"]):r for r in csv.DictReader(f)}
    ink,muted = "#132e3b","#465e68"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"axes.edgecolor":"white",
                         "axes.labelcolor":muted,"xtick.color":muted,"ytick.color":muted,
                         "axes.axisbelow":True,"font.size":10,"xtick.major.size":0,"ytick.major.size":0})
    fig = plt.figure(figsize=(12.8,6.6),facecolor="white")
    fig.text(.05,.916,"Mức tăng mAP của cấu hình đã khóa phụ thuộc vào đối chứng",weight="bold",fontsize=18)
    fig.text(.05,.851,"Cùng CLIP ViT-B/32 và cùng gallery. Vạch ngang biểu diễn khoảng 95% khi lấy mẫu lại theo lớp.",
             fontsize=11,color=muted)
    colors = ("#066d75","#8055a0","#bb4f21")
    for side,(methods,labels,limits,ticks,description) in enumerate((
        (("B1-601","B1-601-times-word"),("B1 mạnh","B1 mạnh × trùng từ"),(-2,12.25),range(-2,13,2),"So với B1 và B1 thêm trùng từ"),
        (("local","withheld"),("Phương pháp cục bộ","Bản chặn thông điệp"),(-.6,1.35),np.arange(-.5,1.26,.25),"Chỉ đổi đầu đọc thị giác"))):
        ax = fig.add_axes([.054+side*.493,.226,.363,.475])
        ax.set_xlim(*limits)
        ax.set_ylim(-.62,7.8)
        ax.set_xticks(ticks,[f"{x:g}".replace(".",",").replace("-","−") for x in ticks])
        ax.set_yticks([])
        ax.grid(axis="x",color="#e4eaed")
        ax.axvline(0,color="#8296a0",linewidth=1.2)
        ax.set_title(description,loc="left",weight="bold",fontsize=12,pad=18)
        for i,k in enumerate(methods):
            ax.text(limits[0],7.12-4*i,labels[i],fontsize=10.7,weight="bold",
                    bbox=dict(facecolor="white",edgecolor="none",pad=1.4))
            for j,s in enumerate(SPLITS):
                y=6.26-i*4-j*.94
                r=db[s,k]
                value,lo,hi=[float(r[key]) for key in ("gain_mAP","lower_95","upper_95")]
                ax.hlines(y,lo,hi,lw=2.1,color=colors[j])
                ax.plot(value,y,"o",color=colors[j],mec="white",ms=8)
                ax.text(1.018,y,vi(value),va="center",color=colors[j],weight="bold",
                        transform=ax.get_yaxis_transform())
        ax.set_xlabel("Chênh lệch mAP (điểm)",labelpad=10)
    for j,label in enumerate(("Ext-1  ·  mAP@all","Ext-2  ·  mAP@200","TU-Berlin  ·  mAP@all")):
        fig.text(.05+j*.259,.068,"●   "+label,color=colors[j],weight="bold",fontsize=11)
    fig.savefig(DIR.parent/"contrasts.png",dpi=135)
    plt.close(fig)


if __name__=="__main__":
    plot()
