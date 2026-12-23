"""Raw per-head value summaries of the approved unlabelled photo reference bank."""

from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.lexical_rank_calibration import head_interchange as heads
from experiments.visual_patch_nullspace import common as shared
from tf_sbir import attainable_head_values as model

data=shared.data
BANK=data.OUT/"value-bank.pt"


def sources(*paths):
    return {**shared.sources(Path(__file__),Path(heads.__file__),Path(model.__file__),*paths)}


def stream(reader, paths):
    mu=torch.tensor(heads.CLIP_MEAN,device="cuda")[:,None,None]
    sd=torch.tensor(heads.CLIP_STD,device="cuda")[:,None,None]
    rows=data.encode.Pixels(data.base.CACHE/"pixels",paths)
    for raw in heads.threaded_batches(rows,48,2,True):
        x=raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        yield heads.read_heads(reader,(x-mu)/sd)


@torch.inference_mode()
def build_bank():
    data.setup()
    meta=data.evaluate.read(data.base.REF/"anchors.json")
    assert meta["rows"]==meta["original"]==4096 and data.encode.sha(data.base.REF/"anchors.pt")==meta["bank_sha256"]
    paths=[p for p in data.evaluate.read(data.base.CACHE/"seen/rows.json") if p.split("/")[1]=="photo"]
    assert data.encode.rows_digest(paths)==meta["ordered_paths_sha256"]
    reader=heads.VisualReadouts(next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt")))
    mem=torch.load(data.base.REF/"anchors.pt",weights_only=True,mmap=True)
    parts,means=[],[];i=0;worst=0.
    for c,a,v in stream(reader,paths):
        read=heads.pooled(a,v)
        m=F.linear(read.flatten(1),reader.blocks[-1].attn.out_proj.weight)
        u=heads.block.head(reader,c,m)
        worst=max(worst,float((u-mem["native"][i:i+len(c)].cuda()).abs().max()),
                  float((F.normalize(m@reader.visual.proj)-mem["patch"][i:i+len(c)].cuda()).abs().max()))
        assert worst<2e-5
        parts.append((read/a.sum(2,keepdim=True)).cpu());means.append(v.mean(2).cpu());i+=len(c)
    assert i==4096
    tmp=BANK.with_suffix(".partial")
    torch.save({"value":torch.cat(parts),"mean":torch.cat(means),"ids":mem["ids"],"sources":sources(),
                "reference":meta["bank_sha256"]},tmp);tmp.replace(BANK)
    data.encode.write_json(data.OUT/"value-bank.json",{"rows":i,"labels":False,"sources":sources(),"reference":meta["bank_sha256"],
                         "sha256":data.encode.sha(BANK),"max_error":worst,"device":torch.cuda.get_device_name()})
    print(i,worst,flush=True)


def bank(meta):
    log=data.evaluate.read(data.OUT/"value-bank.json")
    assert log["sources"]==sources() and log["reference"]==meta["bank_sha256"] and data.encode.sha(BANK)==log["sha256"]
    p=torch.load(BANK,weights_only=True,mmap=True)
    return p["value"].cuda(),p["mean"].cuda()


if __name__=="__main__":build_bank()
