"""Can unlabeled seen photos explain the high common response to sketch directions?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.patch_contrast_subspace import study
from experiments.paired_domain_geometry import reference as old
from tf_sbir import contrast_reference as calibration


data=study.data
model=study.model
origin=study.origin


def sources():
    return {**study.sources(),**old.sources(),**origin.previous.original.capture.common.sources(
        Path(__file__),Path(calibration.__file__))}


def fixed():
    mem,digest=old.study.capture.capture.reference()
    rows=data.evaluate.read(study.origin.CACHE/"seen/rows.json")
    names=[p for p in rows if p.split("/")[1]=="photo"]
    assert data.encode.rows_digest(rows)==old.bank.SEEN
    assert len(names)==4096 and [old.bank.row_id(p) for p in names]==mem["ids"]
    refs,_=study.prepare(names,False)
    return refs,digest


def evaluate(q,g,offset,src,ql,gl):
    stats=[]
    average=0.
    for i in range(0,len(q),256):
        sl=slice(i,i+256)
        z=model.energy(q[sl],g)-offset
        average=average+z.double().sum(0)
        same=ql[sl,None]==gl[None]
        wrong=z.masked_fill(same,-torch.inf).topk(100,1).values.mean(1)
        values=origin.rows(z,src[sl],ql[sl],gl)
        total=(z-z.mean(1,keepdim=True)).square().mean(1)
        stats.append(torch.cat([values,wrong[:,None],total[:,None]],1).cpu())
    common=(average-average.mean())/len(q)
    return torch.cat(stats).numpy(),common.cpu().numpy()


@torch.inference_mode()
def run(split,commit):
    data.setup()
    file=data.OUT/f"axis-{split}.json"
    earlier=data.evaluate.read(file)
    assert earlier["sources"]==study.sources() and earlier["npz_sha256"]==data.encode.sha(file.with_suffix(".npz"))
    _,_,ql,gl,paths,classes,coverage=data.evaluate.load_split(study.origin.CACHE,split)
    src=origin.previous.original.match(paths,ql,gl)
    labels,gallery=ql.cuda(),gl.cuda()
    refs,digest=fixed()
    q,_=study.prepare(paths["sketch"],False)
    g,_=study.prepare(paths["photo"],True)
    target=g["covariance"]
    keys=calibration.templates(refs)
    actual=calibration.offset(target[:64],keys["seen"])
    explicit=model.energy(refs["contrast"],target[:64]).double().mean(0)
    error=float((actual-explicit).abs().max())
    assert error<1e-5,error
    refscores={k:calibration.offset(target,v) for k,v in keys.items()}
    assert (refscores["even"]+refscores["odd"]-2*refscores["seen"]).abs().max()<1e-5
    outputs={"base":(q["contrast"],0.),**{k:(q["contrast"],v) for k,v in refscores.items()}}
    outputs["center_direction"]=(calibration.normalized_center(q["contrast"],refs["contrast"].mean(0)),0.)
    outputs["wrong_read"]=(q["misregistered"],refscores["misregistered"])
    outputs["pc1_both"]=(q["pc1"],refscores["pc1"])
    fields=dict(query_index=np.arange(len(ql)),class_id=ql.numpy(),source_id=src.cpu().numpy())
    results={}
    for key,(axis,offset) in outputs.items():
        z,c=evaluate(axis,target,offset,src,labels,gallery)
        fields[key]=z
        fields[key+"_bias"]=c
        avg=z.mean(0,dtype=float)
        if key=="base":
            base=c
        results[key]=dict(means=avg.tolist(),shared=float(np.mean(c*c)/avg[8]),
                          full=int((z[:,5]<11).sum()),within=int((z[:,4]<11).sum()),
                          explained=1-float(np.mean(c*c)/np.mean(base*base)))
        print(key,results[key]["full"],results[key]["within"],round(avg[6],5),
              round(results[key]["shared"],4),round(results[key]["explained"],4),flush=True)
    out=data.OUT/f"center-{split}.npz"
    np.savez_compressed(out,**fields)
    data.encode.write_json(out.with_suffix(".json"),dict(split=split,classes=classes,coverage=coverage,
        queries=len(ql),photos=len(gl),device=torch.cuda.get_device_name(),seed=42,
        commit=commit,branch=study.BRANCH,sources=sources(),results=results,anchors=len(refs["contrast"]),
        bank=digest,reference=data.encode.sha(file),columns=earlier["columns"],replay=error,
        primary="seen",npz_sha256=data.encode.sha(out),label_diagnostic=True,
        rule="Require seen centering to improve source recall at ten and top-one category accuracy over base, wrong_read and isotropic on both splits before a category pilot."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
