"""Carry the same-image change from native CLS to patch readout onto the existing text query."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.attention_contrast import evaluate_heads as head
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.text_visual_fusion import TextQuery


NAMES=("baseline1","previous","readout_rotation","anchor_rotation","paired_tangents",
       "text_direction_only","rotated_visual_only","wrong_plane","identity")
ELIGIBLE=("previous","readout_rotation","anchor_rotation","paired_tangents")


def rotate(x,y,z):
    # Shortest orthogonal rotation carrying x to y; identity outside their 2-D plane.
    c=(x*y).sum(1,keepdim=True).clamp(-1,1)
    perp=y-c*x
    s=perp.norm(dim=1,keepdim=True)
    regular=s>1e-6
    e=perp/s.clamp_min(1e-6)
    along=(z*x).sum(1,keepdim=True); side=(z*e).sum(1,keepdim=True)
    answer=z+((c-1)*along-s*side)*x+(s*along+(c-1)*side)*e
    # An antipode has no unique shortest axis. All audited inputs lie outside that case.
    assert not ((~regular)&(c<0)).any()
    return torch.where(regular,answer,z)


def tangential(x,y):
    return F.normalize(y-(x*y).sum(1,keepdim=True)*x,dim=1)


def sources():
    return {**head.sources(),str(Path(__file__).relative_to(head.heads.ROOT)):encode.sha(__file__)}


@torch.inference_mode()
def run(split,phase):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if split=="tuberlin":
        decision=evaluate.read(head.OUT/"decision.json")
        assert decision["transport_sources"]==sources() and phase=="full"
    q,g,ql,gl,rows,classes,coverage=evaluate.load_split(head.heads.CACHE,split)
    idx=np.arange(len(ql))
    if phase=="pilot" and split!="seen":
        grouped={}
        for i,p in enumerate(rows["sketch"]):grouped.setdefault(p.split("/")[2],[]).append(i)
        idx=np.sort([i for ids in grouped.values() for i in sorted(ids,key=lambda j:head.hashlib.sha256(
                     ("latent-42/"+rows["sketch"][j]).encode()).digest())[:32]])
    q={k:v[idx] for k,v in q.items()};ql=ql[idx]
    u,p=q["native"],q["patch"]
    token=TextQuery(evaluate.ATOM_BANK)
    t=torch.cat([token.describe(x)[0] for x in u.split(128)])
    rt=rotate(u,p,t);rv=rotate(u,t,p)
    verification=(rotate(u,p,u)-p).abs().max().item()
    assert verification<2e-6 and (rt.norm(dim=1)-1).abs().max()<2e-6
    perm=p.roll(79,dims=1)
    control_dir=tangential(u,perm)
    c=(p*u).sum(1,keepdim=True).clamp(-1,1)
    wrong=c*u+(1-c.square()).clamp_min(0).sqrt()*control_dir
    v0=F.normalize(.75*t+.25*p,dim=1)
    main=F.normalize(.75*rt+.25*p,dim=1)
    bad=F.normalize(.75*rotate(u,wrong,t)+.25*p,dim=1)
    tq=rotate(u,t,tangential(u,p))
    tg=tangential(g["native"],g["patch"])
    out={n:[] for n in NAMES}
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        b=t[sl]@g["native"].T
        scores={"baseline1":b,"previous":.75*b+.25*(p[sl]@g["patch"].T),
                "readout_rotation":main[sl]@g["patch"].T,"anchor_rotation":.75*b+.25*(rv[sl]@g["patch"].T),
                "paired_tangents":.75*b+.25*(tq[sl]@tg.T),"text_direction_only":rt[sl]@g["patch"].T,
                "rotated_visual_only":rv[sl]@g["patch"].T,"wrong_plane":bad[sl]@g["patch"].T,"identity":v0[sl]@g["patch"].T}
        for n,y in scores.items():
            x=y.cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==decision["primary"]):
                vals=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else: vals=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
            if i==0:
                ref=evaluate.evaluate_batch([(x[0],ql[i])],gl,mk,pk)
                assert (vals[0]-ref[0]).abs().max()<1e-6
            out[n].append(vals)
    data={n:torch.cat(val).numpy() for n,val in out.items()}
    score={n:(x.mean(0,dtype=np.float64)*100).tolist() for n,x in data.items()}
    f=head.OUT/f"transport-{phase}-{split}.npz"
    np.savez_compressed(f,**data,query_index=idx,class_id=ql.numpy())
    encode.write_json(f.with_suffix(".json"),{"sources":sources(),"split":split,"phase":phase,"scores":score,
        "queries":len(idx),"photos":len(gl),"coverage":coverage,"npz_sha256":encode.sha(f),"classes":classes,
        "max_rotation_error":verification,"hardware":torch.cuda.get_device_name(),"seed":42})
    print(split,{n:round(score[n][0],3) for n in NAMES},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--split",choices=("seen",)+head.SPLITS,required=True)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    r=p.parse_args();run(r.split,r.phase)
