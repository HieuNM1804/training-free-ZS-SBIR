"""Does the direction associated with sketch contrast carry class evidence independent of layout?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.relation_origin import study as origin
from tf_sbir import patch_contrast_subspace as model
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches

data=origin.data
BRANCH="research/patch-contrast-subspace"


def sources():
    return {**origin.sources(),**origin.previous.original.capture.common.sources(
        Path(__file__),Path(model.__file__),data.ROOT/"tf_sbir/data.py")}


def prepare(paths,keep):
    reader=origin.previous.original.capture.capture.reader()
    grid=origin.capture.prior.method.PatchRelations(device="cuda")
    mu=torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd=torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    hist=defaultdict(list)
    errors=torch.zeros(2)
    for i,b in enumerate(threaded_batches(data.encode.Pixels(origin.CACHE/"pixels",paths),96,2,True)):
        rgb=b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        out=model.extract(reader,(rgb-mu)/sd,grid.order)
        if i%64==0:
            x=out["contrast"][:8]
            y=out["covariance"][:8]
            expected=(x[:,None,:]*(x[:,None,:]@(y.transpose(1,2)@y))).sum(2).flatten()
            obs=model.energy(x,y).diagonal()
            norm=(y@y.transpose(1,2)).flatten(1).norm(dim=1)
            err=torch.stack([(expected-obs).abs().max(),(norm-1).abs().max()])
            errors=torch.maximum(errors,err.cpu())
            print(i,errors.tolist(),flush=True)
        for k,z in out.items():
            if k!="covariance" or keep:
                hist[k].append(z)
    assert errors.max()<1e-4
    result={k:torch.cat(v) for k,v in hist.items()}
    assert all(torch.isfinite(t).all() for t in result.values())
    return result,errors.tolist()


def comparisons(q,g):
    for key in ("contrast","mean","misregistered","pc1","wrong_feature","initial"):
        yield key,model.energy(q[key],g["covariance"])
    yield "reverse",model.energy(g["contrast"],q["covariance"]).T
    for key in ("mean","contrast","pc1"):
        score=q[key]@g[key].T
        yield "square_"+key,score.square()
        if key!="pc1":
            yield "signed_"+key,score
    yield "pc1_target",(q["contrast"]@g["pc1"].T).square()


@torch.inference_mode()
def run(split,commit):
    data.setup()
    _,_,ql,gl,paths,classes,coverage=data.evaluate.load_split(origin.CACHE,split)
    n=len(ql)
    src=origin.previous.original.match(paths,ql,gl)
    labels,gallery=ql.cuda(),gl.cuda()
    q,qe=prepare(paths["sketch"],True)
    g,ge=prepare(paths["photo"],True)
    arrays=dict(query_index=np.arange(n),class_id=ql.numpy(),source_id=src.cpu().numpy())
    accum=defaultdict(list)
    sums={}
    for i in range(0,n,256):
        sl=slice(i,i+256)
        batch={k:v[sl] for k,v in q.items()}
        for name,z in comparisons(batch,g):
            assert z.abs().max()<=1+1e-5
            values=origin.rows(z,src[sl],labels[sl],gallery)
            same=labels[sl,None]==gallery[None]
            rival=z.masked_fill(same,-torch.inf).topk(100,1).values.mean(1)
            centered=z-z.mean(1,keepdim=True)
            total=centered.square().mean(1)
            sums[name]=sums.get(name,0)+centered.double().sum(0)
            accum[name].append(torch.cat([values,rival[:,None],total[:,None]],1).cpu())
        if i%4096==0:
            print(split,i,flush=True)
    report={}
    for name,parts in accum.items():
        a=torch.cat(parts).numpy()
        avg=a.mean(0,dtype=float)
        arrays[name]=a
        common=float((sums[name]/n).square().mean())
        report[name]=dict(means=avg.tolist(),common=common,share=common/avg[-1],
                          full=int((a[:,5]<11).sum()),within=int((a[:,4]<11).sum()))
        print(name,report[name]["full"],report[name]["within"],round(avg[1]-avg[2],5),
              round(avg[1]-avg[7],5),round(avg[6],5),round(report[name]["share"],5),flush=True)
    out=data.OUT/f"axis-{split}.npz"
    np.savez_compressed(out,**arrays)
    data.encode.write_json(out.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        seed=42,queries=n,photos=len(gl),results=report,sources=sources(),branch=BRANCH,commit=commit,
        label_diagnostic=True,device=torch.cuda.get_device_name(),errors=[qe,ge],
        columns=(*origin.SINGLES,"top100wrong","total"),npz_sha256=data.encode.sha(out),
        primary="contrast",rule="Analyze semantic scoring if contrast beats the wrong assignment and feature control in class top-one and full-gallery source hits on both splits."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
