"""Plot class-bootstrap differences directly from the audited evaluation summaries."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

base=Path(__file__).resolve().parent
def read(tag,j):
    return json.loads((base/f"ink_{tag}_{j}.json").read_text(encoding="utf8"))

def fmt(v):
    return f"{v:+.1f}".replace(".",",").replace("-","−")

def plot():
    mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False,
                         "text.color":"#182E42","xtick.color":"#516779","ytick.color":"#182E42"})
    fig,axs=plt.subplots(1,2,figsize=(12.0,4.9))
    fig.subplots_adjust(left=.13,right=.98,wspace=.34,bottom=.19,top=.71)
    fig.text(.035,.915,"Tín hiệu CLS thay đổi AP ở cùng một vị trí như thế nào?",
             fontsize=16,weight="bold")
    fig.text(.035,.846,"Hiệu khi dùng CLS của sketch thay cho CLS của ảnh trắng. Thanh ngang là khoảng 95% theo lớp.",
             fontsize=10.7)
    colors=["#AB5030","#006D72"]
    entries=[]
    for c,label in zip(colors,["48 patch khác lấy từ ảnh trắng  (C − B)",
                               "48 patch khác lấy từ sketch  (F − P)"]):
        entries.append(Line2D([0],[0],marker="o",lw=1.8,color=c,label=label))
    fig.legend(handles=entries,loc="upper center",bbox_to_anchor=(.51,.815),frameon=False,ncol=2,
               columnspacing=4,fontsize=10)
    sets=[]
    for j in "12":
        e=read("effect",j)
        b=read("bias",j)
        sets.append([[e[h]["all"]["white"]["effects"][k] for k in ("C-B","F-P")] for h in ("ab","ba")]+
                    [[b[h]["ap"][k] for k in ("cls_only","cls")] for h in ("white","drawn")])
    vals=np.asarray(sets)
    left=min(-3,5*np.floor((vals[:,:,:,1].min()-1)/5))
    right=5*np.ceil((vals[:,:,:,2].max()+5)/5)
    for col,(ax,table) in enumerate(zip(axs,sets)):
        ax.set_xlim(left,right)
        ax.set_ylim(-.46,3.94)
        ax.set_yticks([3,2,1,0],["Trắng A → B","Trắng B → A","Mọi ô trắng","Mọi ô có nét"])
        ax.tick_params(axis="both",length=0,pad=5)
        ax.grid(axis="x",color="#e3e9ee")
        ax.axvline(0,color="#728597",lw=1)
        ax.axhline(1.5,color="#aab8c2",lw=.85,ls="--")
        ax.text(left,3.68,["Sketchy Ext-1","Sketchy Ext-2"][col],fontsize=11.3,weight="bold")
        for i,group in enumerate(table):
            for k,(v,l,u) in enumerate(group):
                y=3-i+(.155 if k==0 else -.155)
                color=colors[k]
                ax.hlines(y,l,u,color=color,lw=2.1)
                ax.plot(v,y,"o",color=color,markeredgecolor="white",markeredgewidth=.7,ms=7.8)
                ax.text(u+.65,y,fmt(v),va="center",fontsize=9.2,color=color,weight="bold")
        ax.set_xlabel("Chênh lệch AP (điểm)",labelpad=7)
    fig.text(.035,.035,"Hai hàng trên dùng ô trắng thắng theo nhãn ở nửa nguồn rồi chấm nửa đích. Hai hàng dưới lấy trung bình từng sketch trên toàn gallery.",
             fontsize=9.2,color="#41566b")
    fig.savefig(base/"ink_input_paths.png",dpi=175,facecolor="white",metadata={"Software":"Matplotlib"})
    plt.close(fig)

if __name__=="__main__":plot()
