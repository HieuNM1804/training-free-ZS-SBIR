"""Show the two separate visual readouts on the first sketch in the frozen seen manifest."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from experiments.text_visual_fusion import encode, evaluate
from tf_sbir.data import normal_transform
from tf_sbir.text_visual_fusion import VisualReadouts


def angle(u, v):
    return torch.rad2deg(torch.acos((u*v).sum(-1).clamp(-1, 1)))


def figure(image, weight, angle_deg, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    fig.patch.set_facecolor("white")
    for ax in axes[:2]:
        ax.imshow(image.resize((224,224)), extent=(0,7,7,0))
        ax.set(xlim=(0,7), ylim=(7,0))
        ax.axis("off")
    axes[0].set_title("Sketch đầu tiên của tập seen", pad=12)
    axes[1].imshow(weight, extent=(0,7,7,0), interpolation="nearest", cmap="YlOrRd", alpha=.61)
    for v in range(1,7):
        axes[1].axhline(v, color="#fff", alpha=.5, lw=.7)
        axes[1].axvline(v, color="#fff", alpha=.5, lw=.7)
    axes[1].set_title("49 patch gửi tín hiệu vào CLS", pad=12)
    axes[1].text(.5,-.06,"Đỏ đậm = trọng số attention lớn hơn\n(trung bình 12 head)",
                 transform=axes[1].transAxes, ha="center", va="top", fontsize=10)
    ax = axes[2]
    # In this plane u has positive components on the reference and projected directions.
    phi = np.deg2rad(90-angle_deg)
    x, y = np.cos(phi), np.sin(phi)
    for tip, color in [((1,0),"#6b7280"), ((x,y),"#176f93"), ((0,1),"#983d3a")]:
        ax.annotate("", xy=tip, xytext=(0,0), arrowprops={"arrowstyle":"-|>","lw":2.8,"color":color,"mutation_scale":17})
    ax.plot([x,0],[y,y],ls=":",lw=1.4,color="#68707c")
    arc = np.linspace(phi,np.pi/2,70)
    ax.plot(.32*np.cos(arc),.32*np.sin(arc),color="#344256",lw=1.1)
    ax.text(.28,.36,f"{angle_deg:.1f}°",color="#172333",fontsize=12)
    ax.text(.04,1.00,"Sau chiếu",color="#983d3a",va="center")
    ax.text(x-.07,y+.06,"CLIP gốc",ha="right",color="#176f93")
    ax.text(.62,-.10,"Tham chiếu của ảnh",ha="center",color="#535a64")
    ax.set(xlim=(-.12,1.13),ylim=(-.23,1.14),aspect="equal")
    ax.axis("off")
    ax.set_title("Nhánh chiếu trên cùng sketch",pad=12)
    fig.savefig(path, dpi=165, facecolor="white", bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def run(out, checkpoint):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    q, g, _, _, rows, _, _ = evaluate.load_split(out, "seen")
    path = rows["sketch"][0]
    with Image.open(out / "pixels" / path) as im:
        rgb = im.convert("RGB")
    reader = VisualReadouts(checkpoint)
    saved = []
    handle = reader.blocks[-1].register_forward_pre_hook(lambda _, args: saved.append(args[0]))
    vectors = reader(normal_transform()(rgb)[None].cuda())
    handle.remove()
    z = saved[0]
    last = reader.blocks[-1]
    attn = last.attn
    x = last.ln_1(z).transpose(1,0)
    qw, kw, vw = attn.in_proj_weight.chunk(3)
    qb, kb, vb = attn.in_proj_bias.chunk(3)
    query = F.linear(x[:,0], qw, qb).reshape(12,64)
    keys = F.linear(x, kw, kb).reshape(50,12,64).transpose(1,0)
    weights = ((query[:,None]*keys).sum(2)/8).softmax(dim=1)
    per_head = F.linear(x[0,1:], vw).reshape(49,12,64)*weights[:,1:].T[:,:,None]
    per_patch = F.linear(per_head.reshape(49,768),attn.out_proj.weight) @ reader.visual.proj
    sum_error = (F.normalize(per_patch.sum(0),dim=0)-vectors["patch"][0]).abs().max().item()
    assert sum_error < 3e-6
    self_val = F.linear(x[:,0], vw, vb).reshape(12,64)*weights[:,:1]
    muted = z[0]+F.linear(self_val.reshape(1,768),attn.out_proj.weight,attn.out_proj.bias)
    ref = F.normalize(reader.visual.ln_post(muted+last.mlp(last.ln_2(muted)))@reader.visual.proj,dim=-1)
    u, d = vectors["native"], vectors["delivery"]
    signed = (u*ref).sum().item()
    orthogonal = (d*ref).sum().item()
    assert signed > 0 and abs(orthogonal) < 2e-5
    angle_deg = angle(u,d).item()
    dest = out / "evaluation"
    img_path = dest / "two-readouts.png"
    map49 = weights[:,1:].mean(0).reshape(7,7).cpu().numpy()
    figure(rgb, map49, angle_deg, img_path)
    encode.write_json(dest/"directions.json", {"split":"seen","manifest_row":0,"path":path,
        "sha256_input":encode.sha(out/"pixels"/path),"degrees_u_to_projected":angle_deg,
        "degrees_patch_to_projected":angle(vectors["patch"], d).item(),
        "dot_native_reference":signed,"dot_projected_reference":orthogonal,"patch_sum_max_error":sum_error,
        "attention_mean_over_heads":map49.tolist(),"all_seen_patch_vs_projection_degrees":{
            role:evaluate.quantiles(angle(v["patch"],v["delivery"])) for role,v in (("sketch",q),("photo",g))},
        "source_sha256":encode.sha(__file__),"figure_sha256":encode.sha(img_path)})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    args = p.parse_args()
    run(args.out,args.checkpoint)
