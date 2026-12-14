"""Does a single scalar per patch recover the post-LayerNorm correspondence?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.depth_asymmetry_controls import study as ctrl
from tf_sbir import patch_denominator as method
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches


data,study=ctrl.data,ctrl.study


def sources():
    return {**ctrl.sources(),**study.previous.original.capture.common.sources(Path(__file__),Path(method.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    file = data.OUT/f"controls-{split}.json"
    assert data.evaluate.read(file)["sources"]==ctrl.sources()
    _,_,ql,gl,paths,classes,coverage=data.evaluate.load_split(study.CACHE,split)
    names=paths["sketch"]+paths["photo"]
    ref=study.load(names,split,("layer00","layer08"))
    n=len(ql)
    src=study.previous.original.match(paths,ql,gl)
    labels,gallery=ql.cuda(),gl.cuda()
    v=study.previous.original.capture.capture.reader().visual
    grid=study.capture.prior.method.PatchRelations(device="cuda")
    mu=torch.tensor(CLIP_MEAN,device="cuda")[:,None,None]
    sd=torch.tensor(CLIP_STD,device="cuda")[:,None,None]
    storage=defaultdict(list)
    errors=torch.zeros(5,dtype=torch.double)
    offset=0
    for i,b in enumerate(threaded_batches(data.encode.Pixels(study.CACHE/"pixels",names),96,2,True)):
        rgb=b.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255
        raw = v.conv1((rgb-mu)/sd).flatten(2).transpose(1,2)+v.positional_embedding[1:]
        f,parts,check=method.split(raw,v.ln_pre,grid)
        replay=(f["derived"]-ref["layer00"][offset:offset+len(rgb)]).abs().max()
        errors=torch.maximum(errors,torch.cat([check,replay[None]]).cpu())
        offset+=len(rgb)
        for key,x in {**f,"parts":parts}.items():
            storage[key].append(x)
        if i%96==0:
            print(i,errors.tolist(),flush=True)
    assert errors.max()<1e-4 and offset==len(names),errors
    features={}
    for k in list(storage):
        features[k]=torch.cat(storage.pop(k))
    parts=features.pop("parts")
    deep=ref["layer08"]
    arrays=dict(query_index=np.arange(n),class_id=ql.numpy(),source_id=src.cpu().numpy())
    results,ledger={},{}
    for side in ("sketch","photo"):
        def pair(value):
            return (value[:n],deep[n:]) if side=="sketch" else (deep[:n],value[n:])
        def contrasts(value):
            return study.contrasts(*pair(value),src,labels,gallery)
        actual=contrasts(features["derived"])
        terms=torch.stack([contrasts(p) for p in parts.unbind(1)],1)
        deviation=float((actual-terms.sum(1)).abs().max())
        assert deviation<1e-5
        arrays[side+"_terms"]=terms.cpu().numpy()
        arrays[side+"_observed"]=actual.cpu().numpy()
        ledger[side]=dict(margins=study.avg(actual),parts=study.avg(terms),error=deviation)
        print(side,ledger[side],flush=True)
        for key,value in features.items():
            tag=side+"_"+key
            x,y=pair(value)
            z=torch.cat([study.rows(x[i:i+256]@y.T,src[i:i+256],labels[i:i+256],gallery) for i in range(0,n,256)])
            arrays[tag+"_ranks"]=z[:,4:6].cpu().numpy()
            agg=z.new_zeros(len(classes),7,dtype=torch.double)
            agg.index_add_(0,labels,z.double())
            arrays[tag+"_class"]=agg.cpu().numpy()
            results[tag]=dict(full=int((z[:,5]<11).sum()),within=int((z[:,4]<11).sum()),means=study.avg(z))
            print(tag,results[tag]["full"],results[tag]["within"],round(results[tag]["means"][3],6),flush=True)
    out=data.OUT/f"denominator-{split}.npz"
    np.savez_compressed(out,**arrays)
    data.encode.write_json(out.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        sources=sources(),queries=n,photos=len(gl),seed=42,commit=commit,branch=ctrl.BRANCH,ledger=ledger,
        results=results,errors=errors.tolist(),label_diagnostic=True,columns=study.SINGLES,
        terms=("mean_mean","mixed","residual_residual"),reference=data.encode.sha(file),
        device=torch.cuda.get_device_name(),npz_sha256=data.encode.sha(out)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
