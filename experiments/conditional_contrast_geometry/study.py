"""Test an image-specific null for the sketch intensity direction on all original files."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.patch_contrast_subspace import study as axis
from tf_sbir import conditional_contrast_geometry as model


data,origin=axis.data,axis.origin
BRANCH="research/conditional-contrast-geometry"


def sources():
    return {**axis.sources(),**origin.previous.original.capture.common.sources(Path(__file__),Path(model.__file__))}


def block_covariance(q,g):
    left,right=torch.triu_indices(q.size(2),q.size(2),device=q.device)
    result=torch.empty(len(q),len(g),device="cpu")
    for i in range(0,len(q),1024):
        sl=slice(i,i+1024)
        rows=torch.cat([model.vectorize(x,left,right) for x in q[sl].split(96)])
        blocks=[]
        for j in range(0,len(g),384):
            t=model.vectorize(g[j:j+384],left,right)
            blocks.append(rows@t.T)
            del t
        result[sl]=torch.cat(blocks,1).cpu()
        del rows,blocks
        if i%3072==0:
            print("operator",i,torch.cuda.max_memory_allocated(),flush=True)
    return result


def stats(name,z,src,labels,gallery,fields,results):
    stats=[]
    shared=0.
    for i in range(0,len(labels),256):
        sl=slice(i,i+256)
        c=z[sl].cuda()
        y=origin.rows(c,src[sl],labels[sl],gallery)
        centered=c.double()-c.double().mean(1,keepdim=True)
        shared=shared+centered.sum(0)
        wrong=c.masked_fill(labels[sl,None]==gallery[None],-torch.inf).topk(100,1).values.mean(1)
        stats.append(torch.cat([y,wrong[:,None],centered.square().mean(1,keepdim=True)],1).cpu())
    common=(shared/len(labels)).cpu().numpy()
    values=torch.cat(stats).numpy()
    means=values.mean(0)
    fields[name]=values
    fields[name+"_bias"]=common
    results[name]=dict(means=means.tolist(),share=float(np.mean(common**2)/means[-1]),
                       full=int((values[:,5]<11).sum()),within=int((values[:,4]<11).sum()))
    print(name,results[name]["full"],results[name]["within"],round(means[6],5),round(results[name]["share"],5),
          round(means[1]-means[7],5),flush=True)


@torch.inference_mode()
def run(split,commit):
    data.setup()
    _,_,ql,gl,paths,classes,coverage=data.evaluate.load_split(origin.CACHE,split)
    src=origin.previous.original.match(paths,ql,gl)
    labels,gallery=ql.cuda(),gl.cuda()
    q,qe=axis.prepare(paths["sketch"],True)
    g,ge=axis.prepare(paths["photo"],True)
    x=q["covariance"]
    y=g["covariance"]
    torch.cuda.empty_cache()
    covariance=block_covariance(x,y)
    idx=torch.arange(0,len(x),101,device="cuda")
    ref=model.cross(x[idx],y[src[idx]])
    replay=float((ref-covariance[idx.cpu(),src[idx].cpu()].cuda()).abs().max())
    assert replay<1e-4,replay
    fields=dict(query_index=np.arange(len(ql)),class_id=ql.numpy(),source_id=src.cpu().numpy())
    results={}
    stats("covariance",covariance,src,labels,gallery,fields,results)
    for tag in ("contrast","misregistered","pc1"):
        alpha,trace,rest=model.coefficients(q[tag],x)
        fields[tag+"_moments"]=torch.stack([alpha,trace,rest],1).cpu().numpy()
        print(tag,fields[tag+"_moments"].mean(0),flush=True)
        hist={}
        for i in range(0,len(x),256):
            sl=slice(i,i+256)
            direct=axis.model.energy(q[tag][sl],y)
            out=model.read(direct,covariance[sl].cuda(),alpha[sl],trace[sl])
            for key,score in out.items():
                if key in ("trace","projected") and tag!="contrast":
                    continue
                if key not in hist:
                    hist[key]=torch.empty_like(covariance)
                hist[key][sl]=score.cpu()
        for key in list(hist):
            stats(tag+"_"+key,hist.pop(key),src,labels,gallery,fields,results)
    f=data.OUT/f"projection-{split}.npz"
    np.savez_compressed(f,**fields)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        seed=42,queries=len(ql),photos=len(gl),results=results,sources=sources(),commit=commit,branch=BRANCH,
        device=torch.cuda.get_device_name(),replay=replay,encoder=[qe,ge],label_diagnostic=True,
        columns=(*origin.SINGLES,"top100wrong","total"),npz_sha256=data.encode.sha(f),primary="contrast_projection",
        rule="Advance only if the projected contrast improves both category top one and exact-source top ten over the initial direction and the misregistered projection on both Sketchy splits."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
