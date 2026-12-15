"""Plot paired within-class controls without ranking different categories together."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.conditional_spatial_axis.verify import DIR, INDEX, SPLITS, effect

NAVY = "#142F46"
SUB = "#446078"
TEAL = "#006F68"
ORANGE = "#AE4E13"


def estimates(split):
    with np.load(INDEX/f"probe-{split}.npz") as a, np.load(INDEX/f"rank-{split}.npz") as b, \
            np.load(DIR/f"origin-{split}.npz") as c:
        for other in (b,c):
            for key in ("query_index","source_id","class_id"):
                np.testing.assert_array_equal(a[key],other[key])
        group = a["class_id"]
        orders = np.stack([b[tag][:,2] for tag in ("pp","yp","py","yy")])
        axes = np.stack([a["shuffle"][:,4],c["dictionary"][:,2],c["spherical"][:,2],
                         b["yy"][:,2], b["direction"][:,2], b["radius"][:,2]])
        return tuple(np.stack([effect(row,group)[:3] for row in block]) for block in (orders,axes))


def plot():
    fig, (left,right) = plt.subplots(1,2,figsize=(13.6,5.8),gridspec_kw={"width_ratios":[.89,1.1]})
    fig.subplots_adjust(top=.70,bottom=.21,left=.166,right=.96,wspace=.78)
    fig.text(.038,.905,"Từ nào đứng đầu và xác suất tập trung đến đâu?",fontsize=19,
             color=NAVY,weight="bold")
    fig.text(.039,.837,"Tỷ lệ ảnh mẫu thắng 99 ảnh nguồn khác cùng lớp (%)   •   Thanh ngang là khoảng 95% theo lớp",
             color=SUB,fontsize=11)
    names = (["Sketch, sketch","Photo, sketch","Sketch, photo","Photo, photo"],
             ["Tráo từ trong R","Trung bình 601 trục","Hướng ngẫu nhiên¹","Trọng số từ photo",
              "Chuẩn hóa hướng","Phép chiếu 3 chiều"])
    for pane,ax in enumerate((left,right)):
        rows = len(names[pane])
        ax.axvline(50,ls="--",color="#91A6B4",lw=1,zorder=1)
        ax.set_yticks(np.arange(rows)[::-1],labels=names[pane])
        ax.set_xlim((46,70) if pane==0 else (44,77))
        ax.set_xticks(np.arange(50,70 if pane==0 else 76,5))
        ax.set_ylim(-.46,rows-.54)
        ax.set_title(("A    Nguồn thứ tự, nguồn xác suất","B    Tín hiệu vị trí")[pane],
                     loc="left",pad=14,color=NAVY,weight="bold",fontsize=12)
        ax.tick_params(labelsize=10,colors=NAVY,length=0,pad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x",color="#E4EBEF",linewidth=.8)
        for y in range(0,rows,2):
            ax.axhspan(y-.46,y+.46,facecolor="#F3F7FA",zorder=0)
    for i,split in enumerate(SPLITS[:2]):
        color = (TEAL,ORANGE)[i]
        for ax,z in zip((left,right),estimates(split),strict=True):
            mean,lo,hi = z.T
            y = np.arange(len(z))[::-1]+(.137 if i==0 else -.137)
            ax.errorbar(mean,y,xerr=(mean-lo,hi-mean),fmt="o" if i==0 else "s",ms=5.2,
                        color=color,capsize=2,zorder=3,lw=1.5,label=("Ext-1","Ext-2")[i])
            for x,h,v in zip(hi,y,mean,strict=True):
                ax.text(x+.42,h,f"{v:.1f}".replace(".",","),color=color,fontsize=9.2,va="center")
    fig.legend(*left.get_legend_handles_labels(),loc="upper right",frameon=False,
               ncol=2,bbox_to_anchor=(.962,.941),fontsize=11)
    fig.text(.039,.084,"A    Cùng bản đồ photo, chỉ đổi thứ tự tên hoặc dãy xác suất.    B    R là hiệu hai log xác suất trùng dấu.",
             color=SUB,fontsize=10)
    fig.text(.039,.038,"¹   Tích phân giải tích trên các hướng đẳng hướng trong không gian đầu ra CLIP. Các tỷ lệ này không phải mAP.",
             color=SUB,fontsize=9.8)
    fig.savefig(DIR.parent/"spatial-controls.png",dpi=145,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    plot()
