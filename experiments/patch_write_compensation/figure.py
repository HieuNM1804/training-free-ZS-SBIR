"""Draw the additive and finite intervention contrasts on a shared logit scale."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from experiments.word_role_trajectory.verify import DIR as EVENTS, bracket, differences
from experiments.patch_write_compensation.verify import DIR, SPLITS
from experiments.successive_patch_writes.verify import DIR as WRITES


def estimates(split):
    with np.load(EVENTS/f"trajectory-{split}.npz") as z, np.load(EVENTS/f"controls-{split}.npz") as c, np.load(
            WRITES/f"writes-{split}.npz") as d, np.load(DIR/f"compensation-{split}.npz") as e:
        ok = c["local_size"][:,1] > 0
        ids = bracket(z["local_word"][ok],z["local_needed"][ok],z["local_evidence"][ok,0])

        def gap(f):
            x = f["local_source"][ok]
            v = (x[:,4]-x[:,2]).reshape(len(x),-1)
            return differences(v,ids).mean(0)

        block = gap(c)[21:23].sum()
        writes = gap(d).reshape(3,3)
        actual = writes[2,2] - writes[0,2]
        off = writes[2,0] - writes[0,0]
        parts = gap(e)[:4]
        np.testing.assert_allclose(off-actual,parts.sum(),atol=1e-5)
        return np.array([block,actual,off]), parts, len(ids[0])


def label(x):
    return f"{x:.2f}".replace(".",",")


def render():
    ink, muted, grid = "#152e3c","#466370","#dce5e8"
    colors = ("#00786f","#c65829")
    fill = ("#156b7a","#65b3a2","#e2ac53","#803e5e")
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"axes.edgecolor":"white",
        "axes.labelcolor":muted,"xtick.color":muted,"ytick.color":ink,"axes.axisbelow":True,
        "font.size":10,"xtick.major.size":0,"ytick.major.size":0})
    fig = plt.figure(figsize=(13.5,7.2),facecolor="white")
    fig.text(.046,.914,"Block 12 thay đổi tác động của thông điệp từ block 11",weight="bold",fontsize=18)
    fig.text(.046,.856,"Chênh lệch photo trừ sketch trong mức ủng hộ từ cần giữ so với từ gây trượt  ·  Đơn vị logit CLIP",
             fontsize=11,color=muted)
    left = fig.add_axes([.213,.29,.297,.39])
    right = fig.add_axes([.65,.29,.297,.39])
    fig.text(.046,.767,"A    Đóng góp trực tiếp và hai lần bật lại",fontsize=12,weight="bold")
    fig.text(.585,.767,"B    Nguồn chênh lệch giữa hai lần bật lại",fontsize=12,weight="bold")
    y = np.arange(3)[::-1]
    for i,split in enumerate(SPLITS[:2]):
        means, parts, n = estimates(split)
        v = y+(.14 if i==0 else -.14)
        left.barh(v,means,height=.225,color=colors[i],label=f"Ext-{i+1}  ·  {n} ca")
        for j,val in enumerate(means):
            left.text(val+.05,v[j],label(val),va="center",color=colors[i],weight="bold")
        offset = 0
        for j,value in enumerate(parts):
            right.barh(1-i,value,height=.48,left=offset,color=fill[j])
            if value>.24:
                right.text(offset+value/2,1-i,label(value),va="center",ha="center",
                           color="white" if j==0 else ink,weight="bold")
            offset += value
        right.text(offset+.045,1-i,label(offset),va="center",weight="bold")
    for ax,limit in ((left,3.),(right,3.)):
        ax.set_xlim(0,limit)
        ax.set_xticks([0,1,2,3])
        ax.grid(axis="x",color=grid)
        ax.tick_params(axis="y",pad=10)
    left.set_yticks(y,["Phân rã đầu ra\nattention + MLP 11","Bật lại ở block 11\nblock 12 vẫn đọc","Bật lại ở block 11\nblock 12 bị chặn"])
    left.set_ylim(-.57,2.57)
    right.set_yticks([1,0],["Ext-1","Ext-2"])
    right.set_ylim(-.47,1.47)
    left.legend(loc="upper left",bbox_to_anchor=(-.59,1.13),frameon=False,ncol=2,fontsize=10)
    handles = [Patch(facecolor=c,label=t) for c,t in zip(fill,("Attention","MLP","LayerNorm","L2"))]
    right.legend(handles=handles,loc="upper left",bbox_to_anchor=(-.23,1.13),frameon=False,ncol=4,fontsize=10,
                 columnspacing=1.1,handlelength=1.3)
    fig.text(.046,.15,"A    Bật lại chỉ khôi phục tín hiệu patch vào CLS. MLP và các bước sau đó được tính lại.",fontsize=10,color=muted)
    fig.text(.046,.098,"B    Lấy hàng cuối trừ hàng giữa ở A. Các phần được cộng trước khi làm tròn. Mỗi bên dùng cùng prompt drawing.",fontsize=10,color=muted)
    fig.savefig(DIR.parent/"transmission.png",dpi=142)
    plt.close(fig)


if __name__=="__main__":
    render()
