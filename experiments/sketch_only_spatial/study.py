"""Are the apparent benefits for compact sketches due to the fixed prior in the sketch query?"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.spatial_prior_test import study as prior
from tf_sbir import static_patch_read as model

data = prior.data
BRANCH = "research/sketch-only-spatial"
PLAN = ("Change only the sketch visual read, leaving every photo, anchor, text and lexical path "
        "as in the locked static model. Factor the radial log-prior and all remaining differences. "
        "Test whether the within-source spread slope is negative specifically in the prior component. "
        "Control eccentricity in the same regression. No change to the locked method.")
KEYS = ("native","prior","residual","static")


def sources():
    return {**prior.sources(),**prior.common.sources(Path(__file__))}


def extract(reader,refs,paths):
    bank = model.filters(reader)
    group = prior.order.membership("cuda")[0]
    total = torch.zeros(12,49,dtype=torch.float64,device="cuda")
    anchors = []
    for pixels in prior.batches.batches(refs):
        z,_,x = prior.order.logits(reader,pixels,bank)
        total+=prior.order.differences(x,group)[0].double().sum(0)
        anchors.append(model.pool(reader,z,x[1].softmax(-1)))
    mean = (total/len(refs)).float()
    mu,white,_ = prior.single_noun.geometry(torch.cat(anchors).cpu())
    out = {}
    for role in ("sketch","photo"):
        parts = []
        for i,pixels in enumerate(prior.batches.batches(paths[role])):
            z,_,x = prior.order.logits(reader,pixels,bank)
            a,b = x
            logits = torch.stack((a,a+mean,b-mean,b)) if role=="sketch" else b[None]
            y = model.pool(reader,z,logits.softmax(-1))
            parts.append(F.normalize((y-mu)@white,dim=-1))
            if i%96==0:
                print(role,i,flush=True)
        out[role] = torch.cat(parts,dim=1)
        assert torch.isfinite(out[role]).all() and out[role].shape[1]==len(paths[role])
    return out["sketch"],out["photo"][0],mean


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,cov,src,ql,gl,paths,classes,coverage,ids,meta,err,replay = prior.pilot.cross.inputs(split)
    mem,digest = prior.common.capture.reference()
    assert digest==meta["bank_sha256"]
    rows = data.evaluate.read(prior.pilot.reference.CACHE/"seen/rows.json")
    ref = prior.pilot.reference.bank
    anchors = [p for p in rows if p.split("/")[1]=="photo"]
    assert data.encode.rows_digest(rows)==ref.SEEN and len(anchors)==4096
    assert [ref.row_id(p) for p in anchors]==mem["ids"]
    reader = prior.common.capture.reader()
    sketches,photos,avg = extract(reader,anchors,paths)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    arrays = dict(class_id=ql.numpy(),source_id=src.cpu().numpy(),query_index=ids,center=avg.cpu().numpy())
    hist,results = defaultdict(list),{}
    for i in range(0,len(ql),64):
        sl = slice(i,i+64)
        t,_,word,like = prior.common.similarities(q,g,cov,sl)
        for name,z in zip(KEYS,sketches,strict=True):
            v = z[sl] @ photos.T
            for role,score in (("visual",v),("combined",word*(((t+v)/2)*like))):
                ap = data.metric(score,ql[sl],gl,split,canonical=i%4096==0)
                diag = prior.pilot.origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
                hist[role+"_"+name].append(torch.cat((ap,diag),1))
        if i%1024==0:
            print("eval",i,flush=True)
    for key,blocks in hist.items():
        z = arrays[key] = torch.cat(blocks).numpy()
        results[key] = prior.prior.summarize(z)
        print(key,results[key],flush=True)
    f = data.OUT/f"side-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,seed=42,classes=classes,queries=len(ql),
        photos=len(gl),coverage=coverage,sources=sources(),branch=BRANCH,commit=commit,anchors=4096,
        bank=digest,b1_error=err,replay=replay,device=torch.cuda.get_device_name(),results=results,
        order=KEYS,columns=("AP","P",*prior.pilot.origin.SINGLES),plan=PLAN,
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
