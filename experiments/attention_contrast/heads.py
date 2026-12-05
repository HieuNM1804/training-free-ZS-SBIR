"""Isolate the content selected by each CLS head over a spatially uniform read of the same image."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches
from tf_sbir.text_visual_fusion import VisualReadouts,CHECKPOINT_SHA

ROOT=Path(__file__).resolve().parents[2]
CACHE=Path("/kaggle/working/text-query-visual-fusion/run")
DEST=ROOT/"heads"


def heads(reader,pixels):
    vis=reader.visual
    z=vis.conv1(pixels).flatten(2).transpose(1,2)
    z=vis.ln_pre(torch.cat((vis.class_embedding.expand(len(z),1,-1),z),1)+vis.positional_embedding).transpose(1,0)
    for layer in reader.blocks[:-1]:
        z=layer(z)
    attn=reader.blocks[-1].attn
    x=reader.blocks[-1].ln_1(z).transpose(1,0)
    wq,wk,wv=attn.in_proj_weight.chunk(3)
    bq,bk,_=attn.in_proj_bias.chunk(3)
    q=F.linear(x[:,0],wq,bq).reshape(-1,12,64)
    k=F.linear(x,wk,bk).reshape(-1,50,12,64).transpose(1,2)
    a=((q.unsqueeze(2)@k.transpose(2,3))/8.).softmax(-1)[...,1:]
    v=F.linear(x[:,1:],wv).reshape(-1,49,12,64).transpose(1,2)
    chosen=(a@v).squeeze(2)
    uniform=a.sum(3)*v.mean(2)
    return chosen,uniform


@torch.inference_mode()
def run(worker):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    ck=next(Path("/kaggle/input").glob("*/*/clipvit32/ViT-B-32.pt"))
    reader=VisualReadouts(ck)
    linear=reader.blocks[-1].attn.out_proj.weight.T@reader.visual.proj
    mu=torch.tensor(CLIP_MEAN,device="cuda").view(1,3,1,1)
    sd=torch.tensor(CLIP_STD,device="cuda").view(1,3,1,1)
    DEST.mkdir(exist_ok=True)
    signature=encode.sha(__file__)
    n_chunks=evaluate.read(CACHE/"staged.json")["chunks"]
    mincos=1.
    total=0
    start=time.monotonic()
    for n in range(worker,n_chunks,2):
        names=evaluate.read(CACHE/f"chunk-{n:04}.json")
        path=DEST/f"{n:04}.pt"
        sig=(signature,CHECKPOINT_SHA,encode.rows_digest(names))
        if path.is_file():
            assert tuple(torch.load(path,weights_only=True,mmap=True)["signature"])==sig
            continue
        reference=torch.load(CACHE/"features"/f"{n:04}.pt",weights_only=True,mmap=True)["fields"]["patch"]
        s,u=[],[]
        offset=0
        for raw in threaded_batches(encode.Pixels(CACHE/"pixels",names),96,2,True):
            x=raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255.
            chosen,uniform=heads(reader,(x-mu)/sd)
            check=F.normalize(chosen.flatten(1)@linear,dim=1)
            mincos=min(mincos,(check*reference[offset:offset+len(raw)].cuda()).sum(1).min().item())
            assert mincos>.99999 and torch.isfinite(uniform).all()
            s.append(chosen.cpu())
            u.append(uniform.cpu())
            offset+=len(raw)
        tmp=path.with_suffix(".partial")
        torch.save({"chosen":torch.cat(s),"uniform":torch.cat(u),"signature":sig},tmp)
        tmp.replace(path)
        total+=len(names)
        if n%32<2: print(worker,n,total,flush=True)
    if worker==0:
        torch.save(linear.reshape(12,64,512).cpu(),DEST/"projection.pt")
    encode.write_json(DEST/f"worker-{worker}.json",{"rows":total,"min_native_patch_cos":mincos,
        "source":signature,"checkpoint":CHECKPOINT_SHA,"gpu":torch.cuda.get_device_name(),"seconds":time.monotonic()-start})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--worker",type=int,required=True)
    run(p.parse_args().worker)
