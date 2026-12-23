"""Cache the 49 individual summands of the already audited visual patch descriptor."""

import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.text_visual_fusion import encode
from tf_sbir.data import CLIP_MEAN, CLIP_STD, threaded_batches
from tf_sbir.text_visual_fusion import VisualReadouts, CHECKPOINT_SHA


@torch.inference_mode()
def region_messages(reader, x):
    vis=reader.visual
    grid=vis.conv1(x).flatten(2).transpose(1,2)
    z=vis.ln_pre(torch.cat((vis.class_embedding.expand(len(grid),1,-1),grid),dim=1)
                 +vis.positional_embedding).transpose(1,0)
    for layer in reader.blocks[:-1]:
        z=layer(z)
    attention=reader.blocks[-1].attn
    inp=reader.blocks[-1].ln_1(z).transpose(1,0)
    wq,wk,wv=attention.in_proj_weight.chunk(3)
    bq,bk,_=attention.in_proj_bias.chunk(3)
    query=F.linear(inp[:,0],wq,bq).reshape(-1,12,64)
    keys=F.linear(inp,wk,bk).reshape(-1,50,12,64).transpose(1,2)
    a=((query.unsqueeze(2)@keys.transpose(2,3))/8.).softmax(-1)
    values=F.linear(inp[:,1:],wv).reshape(-1,49,12,64)
    weighted=values*a[:,:,0,1:].transpose(1,2).unsqueeze(3)
    return F.linear(weighted.flatten(2),attention.out_proj.weight)@vis.proj


@torch.inference_mode()
def run(cache, dest, worker, workers):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    dest.mkdir(exist_ok=True,parents=True)
    ck=next(Path("/kaggle/input").glob("*/*/clipvit32/ViT-B-32.pt"))
    reader=VisualReadouts(ck)
    mu=torch.tensor(CLIP_MEAN,device="cuda").view(1,3,1,1)
    sd=torch.tensor(CLIP_STD,device="cuda").view(1,3,1,1)
    source=encode.sha(__file__)
    chunks=json.loads((cache/"staged.json").read_text())["chunks"]
    total=0
    err=0.
    mincos=1.
    start=time.monotonic()
    for idx in range(worker,chunks,workers):
        names=json.loads((cache/f"chunk-{idx:04}.json").read_text())
        sig=[encode.rows_digest(names),CHECKPOINT_SHA,source]
        path=dest/f"{idx:04}.pt"
        if path.is_file():
            assert torch.load(path,weights_only=True,mmap=True)["signature"]==sig
            continue
        reference=torch.load(cache/"features"/f"{idx:04}.pt",weights_only=True,mmap=True)["fields"]["patch"]
        vectors=[]
        magnitudes=[]
        offset=0
        for raw in threaded_batches(encode.Pixels(cache/"pixels",names),80,2,True):
            x=raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255.
            msg=region_messages(reader,(x-mu)/sd)
            lengths=msg.norm(dim=2)
            norm=F.normalize(msg,dim=2).half()
            reconstructed=F.normalize((norm.float()*lengths[:,:,None]).sum(1),dim=1)
            orig=reference[offset:offset+len(raw)].cuda()
            err=max(err,(orig-reconstructed).abs().max().item())
            mincos=min(mincos,(orig*reconstructed).sum(1).min().item())
            assert mincos>.99999 and torch.isfinite(norm).all()
            vectors.append(norm.cpu())
            magnitudes.append(lengths.cpu())
            offset+=len(raw)
        assert offset==len(names)
        tmp=path.with_suffix(".partial")
        torch.save({"vectors":torch.cat(vectors),"mass":torch.cat(magnitudes),"signature":sig},tmp)
        tmp.replace(path)
        total+=offset
        if idx%24<workers:
            print(worker,idx,total,round(time.monotonic()-start,1),flush=True)
    encode.write_json(dest/f"worker-{worker}.json",{"device":torch.cuda.get_device_name(),
        "code":source,"checkpoint":CHECKPOINT_SHA,"processed":total,"min_replay_cosine":mincos,
        "max_replay_error":err,"seconds":time.monotonic()-start})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,default=Path("/kaggle/working/text-query-visual-fusion/run"))
    p.add_argument("--dest",type=Path,default=Path("/kaggle/working/latent-evidence-sbir/regions"))
    p.add_argument("--worker",type=int,required=True)
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    run(a.cache,a.dest,a.worker,a.workers)
