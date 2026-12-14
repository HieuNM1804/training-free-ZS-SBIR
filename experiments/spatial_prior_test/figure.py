"""Fixed radial tendency and its contribution to retrieval, from the archived 4096-photo control."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from experiments.spatial_prior_test.verify import DIR,CUBE,SPLITS,effect,increments,metrics


def plot():
    ink,muted = "#132e3b","#465e68"
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"axes.edgecolor":"white",
                         "axes.labelcolor":muted,"xtick.color":muted,"ytick.color":muted,
                         "axes.axisbelow":True,"font.size":10,"xtick.major.size":0,"ytick.major.size":0})
    fig = plt.figure(figsize=(12,6.1),facecolor="white")
    fig.text(.05,.91,"Ưu tiên vị trí gần tâm giải thích một phần mức tăng mAP ảnh–ảnh",weight="bold",fontsize=17)
    fig.text(.05,.847,"Đổi query của CLS, giữ nguyên key và value của từng patch. Mọi head đều phân bổ tổng trọng số 1 cho 49 patch.",
             fontsize=10.8,color=muted)
    ax = fig.add_axes([.05,.20,.29,.53])
    cmap = LinearSegmentedColormap.from_list("change",["#a23a1c","#fcf7ea","#005d5a"])
    with np.load(DIR/"prior-sketchy_1.npz") as a:
        grid = a["center"][0].mean(0,dtype=float).reshape(7,7)
    ax.imshow(grid,vmin=-.55,vmax=.55,cmap=cmap)
    for i,j in np.ndindex(7,7):
        ax.text(j,i,f"{grid[i,j]:.2f}".replace(".",",").replace("-","−"),ha="center",va="center",
                fontsize=8.9,weight="bold",color="white" if abs(grid[i,j])>.3 else ink)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Thay đổi logit theo bán kính",loc="left",weight="bold",fontsize=11.5,pad=10)
    ax = fig.add_axes([.55,.24,.394,.47])
    ax.set_title("Đóng góp vào mAP (điểm)",loc="left",fontsize=11.5,pad=22,weight="bold")
    labels = ("Ưu tiên chung\ntheo bán kính","Phần riêng theo ảnh\ncủa từng bán kính","Trong từng nhóm\ncùng bán kính")
    colors = ("#066d75","#8055a0")
    ax.set_yticks([4,2,0],labels)
    ax.tick_params(axis="y",pad=14)
    ax.set_xticks([-1,0,1,2,3])
    ax.set_xlim(-1.05,3.18)
    ax.set_ylim(-.95,4.93)
    ax.grid(axis="x",color="#e2e9ed")
    ax.axvline(0,color="#79919d",lw=1.2)
    for j,s in enumerate(SPLITS[:2]):
        with np.load(DIR/f"prior-{s}.npz") as a:
            values = {ix:metrics(a,label)["visual"] for ix,label in zip(np.ndindex(2,2,2),CUBE)}
            parts = increments(values)
            for i in range(3):
                center,lo,hi,_ = effect(parts[:,i],a["class_id"])
                y = 4-2*i+.31-.62*j
                ax.hlines(y,lo,hi,lw=2.2,color=colors[j])
                ax.plot(center,y,"o",ms=8,mec="white",color=colors[j])
                ax.text(hi+.09,y,f"{center:.2f}".replace(".",","),va="center",color=colors[j],weight="bold")
    for j,name in enumerate(("Ext-1","Ext-2")):
        fig.text(.55+.125*j,.128,"●  "+name,weight="bold",fontsize=10,color=colors[j])
    fig.text(.79,.128,"Khoảng 95% theo lớp",color=muted,fontsize=9.5)
    fig.text(.053,.124,"Trung bình 12 head trên 4.096 photo seen",color=muted,fontsize=9.5)
    fig.text(.053,.047,"Màu xanh biểu thị logit tăng, màu cam biểu thị logit giảm. Đo trên 800 / 672 sketch với toàn bộ photo ở mỗi split.",
             color=muted,fontsize=9.8)
    fig.savefig(DIR.parent/"radius.png",dpi=138)
    plt.close(fig)


if __name__=="__main__":
    plot()
