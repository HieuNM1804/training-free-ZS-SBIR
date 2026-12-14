"""Falsification tests for depth, pixel layout, displacement and spatial registration."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.relation_origin import study
from tf_sbir import depth_asymmetry_controls as model
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches


data=study.data
BRANCH="research/depth-asymmetry-controls"


def sources():
    return {**study.sources(), **study.previous.original.capture.common.sources(
        Path(__file__), Path(model.__file__),data.ROOT/"tf_sbir/data.py")}


def controls():
    for code in ("joint","cka","distance","site","null"):
        yield "forward_"+code,"early_"+code,"deep_"+code
        yield "reverse_"+code,"deep_"+code,"early_"+code
        yield "both8_"+code,"deep_"+code,"deep_"+code
        yield "both0_"+code,"early_"+code,"early_"+code
    for code in ("rgb_mean","rgb_variance","rgb_std","conv","raw","isotropic","no_position"):
        yield "input_"+code,code,"deep_joint"
        yield "inv_"+code,"deep_joint",code
    yield "break_sketch","early_unpaired","deep_joint"
    yield "break_photo","early_joint","deep_unpaired"


@torch.inference_mode()
def run(split,commit):
    data.setup()
    _,_,ql,gl,paths,classes,coverage=data.evaluate.load_split(study.CACHE,split)
    names=paths["sketch"]+paths["photo"]
    ref=study.load(names,split,("layer00","layer08"))
    n=len(ql)
    src=study.previous.original.match(paths,ql,gl)
    labels,gallery=ql.cuda(),gl.cuda()
    reader=study.previous.original.capture.capture.reader()
    grid=study.capture.prior.method.PatchRelations(device="cuda")
    mu=torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd=torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    usage=defaultdict(list)
    for i,b in enumerate(threaded_batches(data.encode.Pixels(study.CACHE/"pixels",names),96,2,True)):
        rgb=b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        a=model.encode(reader,rgb,grid,mu,sd)
        for k,x in a.items():
            usage[k].append(x)
        if i%96==0:
            print(i,torch.cuda.memory_allocated(),flush=True)
    f={}
    for k in list(usage):
        f[k]=torch.cat(usage.pop(k))
        assert torch.isfinite(f[k]).all()
    errors=[float((f[k]-ref[j]).abs().max()) for k,j in (("early_joint","layer00"),("deep_joint","layer08"))]
    assert max(errors)<1e-4,errors
    arrays=dict(class_id=ql.numpy(),query_index=np.arange(n),source_id=src.cpu().numpy())
    results={}
    for tag,left,right in controls():
        q,g=f[left][:n],f[right][n:]
        z=torch.cat([study.rows(q[i:i+256]@g.T,src[i:i+256],labels[i:i+256],gallery) for i in range(0,n,256)])
        # Retain exact midranks per query. Summarize means of scores and wins per class.
        agg=z.new_zeros(len(classes),7,dtype=torch.double)
        agg.index_add_(0,labels,z.double())
        arrays[tag+"_class"]=agg.cpu().numpy()
        arrays[tag+"_ranks"]=z[:,4:6].cpu().numpy()
        results[tag]=dict(sketch=left,photo=right,full=int((z[:,5]<11).sum()),
            within=int((z[:,4]<11).sum()),means=study.avg(z))
        print(tag,results[tag]["full"],results[tag]["within"],round(results[tag]["means"][3],5),flush=True)
    out=data.OUT/f"controls-{split}.npz"
    np.savez_compressed(out,**arrays)
    data.encode.write_json(out.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        sources=sources(),queries=n,photos=len(gl),seed=42,commit=commit,branch=BRANCH,
        results=results,errors=errors,label_diagnostic=True,columns=study.SINGLES,
        device=torch.cuda.get_device_name(),npz_sha256=data.encode.sha(out)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
