"""Paired estimates and intervals for the single-channel exchange."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.endpoint_rotation_average.verify import DIR, SPLITS, effect

INK,BLUE,GOLD,SUB = "#18334a","#007666","#ac4e13","#506473"


def plot():
    fig,axes = plt.subplots(1,2,figsize=(12.8,5.4),sharey=True)
    fig.subplots_adjust(left=.19,right=.945,bottom=.23,top=.70,wspace=.22)
    fig.text(.035,.90,"Đổi từ hay đổi bố cục nét làm thay đổi điểm khớp?",color=INK,fontsize=18,weight="bold")
    fig.text(.036,.827,"Giữ photo nguồn cố định   •   Tỷ lệ bản vẽ thật được điểm cao hơn sau khi đổi một kênh   •   Khoảng 95% theo lớp",
             color=SUB,fontsize=10.5)
    names = ("T  ·  Đổi từ", "T  ·  Đổi nét", "E  ·  Đổi nét", "Trùng từ W", "B1 mạnh")
    tags = ("conditional","detail","energy","word","b1")
    y = np.arange(len(tags))[::-1]
    for j,(s,ax) in enumerate(zip(SPLITS[:2],axes,strict=True)):
        with np.load(DIR/f"donors-{s}.npz") as z:
            data = np.stack([[effect(z[k][:,i],z["class_id"])[:3] for k in tags] for i in (5,6)])
        ax.axvline(50,ls="--",lw=1,c="#8299a7")
        ax.set_xlim(46,106)
        ax.set_ylim(-.55,4.6)
        ax.set_xticks([50,60,70,80,90,100],["50%","60%","70%","80%","90%","100%"])
        ax.set_yticks(y,labels=names)
        ax.tick_params(length=0,pad=8,colors=INK,labelsize=10)
        ax.spines[:].set_visible(False)
        ax.set_title("Sketchy Ext-"+str(j+1),loc="left",color=INK,weight="bold",fontsize=12,pad=11)
        ax.grid(axis="x",color="#e2e9ee")
        for v in range(0,5,2):
            ax.axhspan(v-.47,v+.47,color="#f3f7fa",zorder=0)
        for i,result in enumerate(data):
            mean,lo,hi = result.T
            row = y+(.145 if i==0 else -.145)
            color = (BLUE,GOLD)[i]
            ax.errorbar(mean,row,xerr=(mean-lo,hi-mean),color=color,fmt=("o","s")[i],
                        capsize=2,lw=1.7,label=("Khác nguồn cùng lớp","Khác lớp")[i])
            for h,r,v in zip(hi,row,mean,strict=True):
                ax.text(h+.65,r,f"{v:.1f}".replace(".",","),color=color,fontsize=9,va="center")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower left",bbox_to_anchor=(.177,.068),
               ncol=2,frameon=False,fontsize=10)
    fig.text(.036,.036,"T dùng hướng của từ trùng. E là năng lượng chiếu không cần từ. Các điểm B1 và W sử dụng toàn bộ kênh tên của sketch.",
             color=SUB,fontsize=9.5)
    fig.savefig(DIR.parent/"channel-exchange.png",dpi=139,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot()
