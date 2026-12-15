"""Render the five paired protocol contrasts from verified numerical summaries."""

import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DIR = Path(__file__).resolve().parents[2]/"docs/results/fixed-prefix-routing"
LABELS = [
    ("full","b1","Hệ đầy đủ so với B1"),
    ("full","raw","Hệ đầy đủ so với trùng từ"),
    ("full","product","Hệ đầy đủ so với B1 × trùng từ"),
    ("filters","previous","Đổi bộ đọc thị giác"),
    ("full","filters","Thêm kiểm chứng theo tên"),
]


def number(x):
    return f"{x:+.3f}".replace(".",",").replace("-","−")


def draw():
    with (DIR/"contrasts.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert [(x["method"],x["reference"]) for x in rows]==[x[:2] for x in LABELS]
    data = np.array([[float(r[k]) for k in ("AP_difference","low","high","joint_low","joint_high")] for r in rows])
    ink,sub,grid,blue,orange = "#142D46","#405971","#DCE5EF","#086C7C","#B14F20"
    fig = plt.figure(figsize=(13.2,6.55),facecolor="white")
    fig.text(.038,.923,"Phần nào cải thiện mAP?",fontsize=22,weight="bold",color=ink)
    fig.text(.038,.865,"Trung bình đều Ext-1, Ext-2 và TU-Berlin  •  Cùng 601 tên và cặp prompt quy định",
             fontsize=12.3,color=sub)
    ax = fig.add_axes([.342,.237,.345,.502])
    ax.set_xlim(min(-1,np.floor(data[:,3].min())),np.ceil(data[:,4].max())+.2)
    ax.set_ylim(-.55,4.55)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_yticks([])
    ax.axvline(0,color=ink,lw=1.4)
    ax.grid(axis="x",color=grid,lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x",labelsize=10,color=grid,labelcolor=sub)
    ax.set_xlabel("Chênh lệch mAP (điểm)",color=sub,fontsize=11)
    for x,title in ((.038,"SO SÁNH"),(.719,"MỨC TĂNG"),(.831,"KHOẢNG ĐỒNG THỜI 95%")):
        fig.text(x,.765,title,color=sub,weight="bold",fontsize=9.5)
    for j,((_,_,name),vals) in enumerate(zip(LABELS,data,strict=True)):
        mean,lo,hi,a,b = vals
        y = 4-j
        cy = fig.transFigure.inverted().transform(ax.transData.transform([0,y]))[1]
        color = blue if a>0 else orange
        fig.text(.038,cy,name,va="center",fontsize=12.5,color=ink)
        fig.text(.785,cy,number(mean),ha="right",va="center",fontsize=12.5,color=color,weight="bold")
        fig.text(.967,cy,f"[{number(a)},  {number(b)}]",ha="right",va="center",fontsize=12,color=ink)
        ax.plot([a,b],[y,y],color=color,lw=1.5,marker="|",ms=9,mew=1.5)
        ax.plot([lo,hi],[y,y],color=color,lw=6,alpha=.66,solid_capstyle="round")
        ax.scatter([mean],[y],c=[color],s=93,edgecolors="white",linewidths=1.2,zorder=4)
    fig.text(.038,.098,"Chấm biểu thị trung bình. Nét đậm là khoảng 95% từng phép so sánh. Nét mảnh xét đồng thời cả năm.",
             color=ink,fontsize=11.3)
    fig.text(.038,.048,"Lấy mẫu lại theo lớp 5.000 lần. Màu cam đánh dấu khoảng đồng thời chứa 0. Chưa hiệu chỉnh cho lựa chọn phương pháp.",
             color=sub,fontsize=10.4)
    fig.savefig(DIR/"contrasts.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    draw()
