"""Test how much of a spatial match can be explained by the two endpoints' radii."""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.relation_origin import study as origin
from tf_sbir import radial_structure_bias as model


data=origin.data
BRANCH="research/radial-structure-bias"


def sources():
    return {**origin.sources(),**origin.previous.original.capture.common.sources(Path(__file__),Path(model.__file__))}


def inputs(paths,split):
    rows=origin.load(paths["sketch"]+paths["photo"],split,("layer00","layer08"))
    n=len(paths["sketch"])
    return rows["layer00"][:n],rows["layer08"][n:]


def alternatives(q,g,grid):
    yield "direct",q,g
    for control in (False, True):
        axes=model.basis(grid,control=control)
        a,b=model.split(q,axes)
        c,d=model.split(g,axes)
        name="null_" if control else ""
        yield name+"rings",a,c
        yield name+"residual",b,d


def diagnostic(x,y,src,labels,gallery):
    pref=y.double() @ x.double().mean(0)
    pref=pref-pref.mean()
    # Only for measuring the concentration of scores after prediction.
    total,ranks,columns=[],[],[]
    for i in range(0,len(labels),256):
        sl=slice(i,i+256)
        score=x[sl]@y.T
        centered=score.double()-score.double().mean(1,keepdim=True)
        total.append(centered.square().mean(1))
        columns.append((centered*pref[None]).mean(1))
        ranks.append(origin.rows(score,src[sl],labels[sl],gallery))
    z=torch.cat(ranks)
    return z,torch.stack([torch.cat(total),torch.cat(columns)],1),pref


@torch.inference_mode()
def run(split,commit):
    data.setup()
    _,_,ql,gl,paths,classes,coverage=data.evaluate.load_split(origin.CACHE,split)
    q,g=inputs(paths,split)
    src=origin.previous.original.match(paths,ql,gl)
    labels,gallery=ql.cuda(),gl.cuda()
    grid=origin.capture.prior.method.PatchRelations(device="cuda")
    fields=dict(query_index=np.arange(len(ql)),class_id=ql.numpy(),source_id=src.cpu().numpy())
    report={}
    for name,x,y in alternatives(q,g,grid):
        z,t,preference=diagnostic(x,y,src,labels,gallery)
        fields[name]=z.cpu().numpy()
        fields[name+"_pref"]=preference.cpu().numpy()
        fields[name+"_energy"]=t.cpu().numpy()
        report[name]=dict(dim=x.shape[1],full=int((z[:,5]<11).sum()),within=int((z[:,4]<11).sum()),
                          means=origin.avg(z),total=origin.avg(t),shared=float(t[:,1].mean()/t[:,0].mean()))
        print(name,report[name],flush=True)
    for null in ("","null_"):
        diff=fields["direct"][:,:3]-fields[null+"rings"][:,:3]-fields[null+"residual"][:,:3]
        assert np.abs(diff).max()<1e-5
    output=data.OUT/f"radial-{split}.npz"
    np.savez_compressed(output,**fields)
    data.encode.write_json(output.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        commit=commit,results=report,sources=sources(),branch=BRANCH,device=torch.cuda.get_device_name(),
        queries=len(ql),photos=len(gl),npz_sha256=data.encode.sha(output),seed=42,label_diagnostic=True,
        columns=origin.SINGLES,rule="Run semantic pilot only if subtracting the radial expectation reduces common energy share and improves source recall at ten relative to the intact and shuffled controls on both splits."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
