"""Does better raw CLS retrieval also improve the unchanged dictionary and text pathways?"""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch

from experiments.cls_redistribution_control import study as ar
from tf_sbir.text_visual_fusion import TextQuery

data = ar.data
BRANCH = "research/redistribution-text-transfer"
PLAN = ("Compare the original, redistributed, and fixed-query redistributed CLS descriptors. "
        "For each, keep the original prompts, 601/30 historical query and unmodified word overlap. "
        "Measure visual, B1, word and B1 times word directly. Exchange the two image sides and "
        "the side used to compute word agreement. No anchors, calibration, or selection.")
READS = ("native","ar","static")
NAMES = ("visual","text","word","joint")


def sources():
    return {**ar.sources(),**ar.earlier.pilot.common.sources(Path(__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    reader = ar.earlier.pilot.common.capture.reader()
    ids = ar.earlier.probe.pilot(paths["sketch"])
    src = ar.earlier.pilot.origin.previous.original.match(paths,ql,gl)[ids]
    query = TextQuery(data.ROOT/"baselines/text601_k8_sum/constants.pt")
    words = data.word_banks()
    rows = [paths["sketch"][i] for i in ids]+paths["photo"]
    blocks = []
    for i,batch in enumerate(ar.earlier.batches(rows)):
        _,seq = ar.earlier.model.trace(reader,batch)
        v,err = ar.model.outputs(reader,seq)
        assert err<1e-5
        blocks.append(v[[0,1,3]])
        if i%96==0:
            print("features",i,flush=True)
    features = torch.cat(blocks,1)
    n = len(ids)
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    assert torch.isfinite(features).all() and features.shape==(3,len(rows),512)
    peak = (features[0]-torch.cat((q["native"][ids],g["native"]))).abs().max()
    assert peak<1e-4
    native = features[:,:n]
    galleries = features[:,n:]
    text = torch.stack([data.base.historical()(query,z,601,30) for z in native])
    arrays = dict(class_id=ql[ids].numpy(),query_index=ids,source_id=src.cpu().numpy())
    probs = []
    for role,x,word in (("sketch",native,words["source"]),("photo",galleries,words["target"])):
        logits = 100*(x @ word.T)
        log = logits.log_softmax(-1)
        a = log.exp()
        probs.append(a)
        entropy = -(a*log).sum(-1)
        tv = (a-a[:1]).abs().sum(-1)/2
        same = (a.argmax(-1)==a[0].argmax(-1)).float()
        arrays[role] = torch.stack((entropy,tv,same,logits.std(-1),a.amax(-1)),-1).transpose(0,1).cpu().numpy()
    hist,results = defaultdict(list),{}
    for i in range(0,n,64):
        sl = slice(i,i+64)
        baseline = text[0,sl] @ galleries[0].T
        w0 = probs[0][0,sl] @ probs[1][0].T
        for j,k in product(range(3),repeat=2):
            if j!=k and j*k!=0:
                continue
            v = native[j,sl] @ galleries[k].T
            t = text[j,sl] @ galleries[k].T
            w = probs[0][j,sl] @ probs[1][k].T
            scores = dict(visual=v,text=t,word=w,joint=w*t)
            if j==k!=0:
                scores.update(native_words=w0*t,native_text=w*baseline)
            for name,score in scores.items():
                ap = data.metric(score,ql[ids[sl]],gl,split,canonical=i==0)
                diag = ar.earlier.pilot.origin.rows(score,src[sl],ql[ids[sl]].cuda(),gl.cuda()).cpu()
                hist[f"{name}_{j}{k}"].append(torch.cat((ap,diag),1))
        if i%256==0:
            print("eval",i,flush=True)
    for name,parts in hist.items():
        v = arrays[name] = torch.cat(parts).numpy()
        results[name] = ar.primary.summarize(v)
        print(name,results[name],flush=True)
    f = data.OUT/f"text-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,classes=classes,queries=len(ql),photos=len(gl),
        coverage=coverage,device=torch.cuda.get_device_name(),seed=42,anchors=0,commit=commit,branch=BRANCH,
        sources=sources(),plan=PLAN,results=results,pilot=n,replay=float(peak),reads=READS,k=601,beta=30,
        stats=("entropy","tv","same_top","logit_sd","max_prob"),columns=("AP","P",*ar.earlier.pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
