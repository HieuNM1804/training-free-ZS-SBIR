"""Store each image's pooled head values and the affine directions fixed by all its patches."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.attainable_head_values import states

data=states.data
DEST=data.ROOT/"head-fields"


def sources():
    return states.sources(Path(__file__))


@torch.inference_mode()
def run(worker):
    data.setup()
    t=time.monotonic()
    want={p for s in data.SPLITS for p in data.evaluate.read(data.base.CACHE/s/"rows.json")}
    through=max(data.evaluate.read(data.base.CACHE/s/"ready.json")["through_chunk"] for s in data.SPLITS)
    reader=states.heads.VisualReadouts(next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt")))
    eye=torch.eye(64,device="cuda")
    tri=torch.triu_indices(64,64,device="cuda")
    DEST.mkdir(exist_ok=True)
    code=sources()
    worst=0.;max_compression=0.;count=0;low_rank=64;high_rank=0
    for n in range(worker,through,2):
        rows=data.evaluate.read(data.base.CACHE/f"chunk-{n:04}.json")
        use=[i for i,p in enumerate(rows) if p in want]
        if not use:continue
        keys=[rows[j] for j in use]
        sig=(data.encode.rows_digest(keys),code)
        file=DEST/f"{n:04}.pt"
        if file.exists():
            v=torch.load(file,mmap=True,weights_only=True)
            assert v["signature"]==sig
            worst=max(worst,v["replay"]);max_compression=max(max_compression,v["compression"])
            low_rank=min(low_rank,v["min_rank"]);high_rank=max(high_rank,v["max_rank"])
            count+=len(use);continue
        baseline=torch.load(data.base.CACHE/f"features/{n:04}.pt",mmap=True,weights_only=True)["fields"]
        point,normal=[],[];i=0;local_error=0.;local_comp=0.;lo=64;hi=0
        for c,a,x in states.stream(reader,keys):
            group=use[i:i+len(x)]
            read=states.heads.pooled(a,x)
            m=F.linear(read.flatten(1),reader.blocks[-1].attn.out_proj.weight)
            u=states.heads.block.head(reader,c,m)
            local_error=max(local_error,float((u-baseline["native"][group].cuda()).abs().max()),
                            float((F.normalize(m@reader.visual.proj)-baseline["patch"][group].cuda()).abs().max()))
            assert local_error<2e-5
            frame,rank=states.model.affine_frame(x)
            outside=eye-frame@frame.transpose(2,3)
            packed=outside[:,:,tri[0],tri[1]]
            compact=packed.half()
            rel=(packed-compact.float()).norm(dim=2)/packed.norm(dim=2).clamp_min(1e-8)
            local_comp=max(local_comp,float(rel.max()))
            assert local_comp<.001
            lo=min(lo,int(rank.min()));hi=max(hi,int(rank.max()))
            point.append((read/a.sum(2,keepdim=True)).cpu());normal.append(compact.cpu());i+=len(x)
        assert i==len(keys)
        temp=file.with_suffix(".partial")
        torch.save({"ids":use,"point":torch.cat(point),"normal":torch.cat(normal),"min_rank":lo,"max_rank":hi,
                    "replay":local_error,"compression":local_comp,"signature":sig},temp)
        temp.replace(file)
        worst=max(worst,local_error);max_compression=max(max_compression,local_comp);low_rank=min(low_rank,lo);high_rank=max(high_rank,hi)
        count+=len(keys)
        if n%12<2:print(worker,n,count,round(time.monotonic()-t,1),flush=True)
    data.encode.write_json(DEST/f"worker-{worker}.json",{"worker":worker,"rows":count,"sources":code,"replay":worst,
                 "compression":max_compression,"min_rank":low_rank,"max_rank":high_rank,"seconds":time.monotonic()-t})
    print(worker,count,worst,max_compression,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--worker",type=int,choices=(0,1),required=True)
    run(parser.parse_args().worker)
