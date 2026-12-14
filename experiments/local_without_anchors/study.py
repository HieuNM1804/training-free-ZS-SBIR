"""Full crossed lexical ablation from pixels. Fixed unmodified B1 and direct static cosine."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.static_patch_read import study
from experiments.layernorm_fiber import independent
from experiments.last_query_specificity import study as previous
from tf_sbir import local_without_anchors as api
from tf_sbir import local_agreement_retrieval

data = study.data
BRANCH = "research/local-without-anchors"
PLAN = ("Only 111 can advance. Use raw B1 k 601 beta 30 and the direct static visual cosine. "
        "Remove all seen references, dual geometry, and covariance. Keep original local lexical "
        "evidence including the sketch prior. Test reflection, local read and agreement with the "
        "prior as separate factors. No hyperparameter search. Transfer if both exceed 75, beat "
        "the reference-free 000 control, and gain at least five points over strong historical B1.")


def sources():
    return {**study.sources(),**previous.sources(),**independent.sources(),**study.common.sources(
        Path(__file__),Path(api.__file__),Path(local_agreement_retrieval.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    calc = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    model = api.LocalWithoutAnchors(calc)
    src = study.pilot.origin.previous.original.match(paths,ql,gl)
    features,errors = {},{}
    for role in ("sketch","photo"):
        hist = defaultdict(list)
        for i,batch in enumerate(previous.batches(paths[role])):
            part = model.encode(batch,role,controls=True)
            if i==0:
                expected = {k:part[k] for k in ("point","lexical","visual")}
                errors[role] = independent.verify_batch(model,paths[role][:len(batch)],role,expected)
            for k,v in part.items():
                hist[k].append(v)
            if i%96==0:
                print(role,i,flush=True)
        features[role] = {k:torch.cat(v) for k,v in hist.items()}
        assert all(len(z)==len(paths[role]) and torch.isfinite(z).all() for z in features[role].values())
    assert not any(p.requires_grad or p.grad is not None for p in model.reader.visual.parameters())
    q,g = features["sketch"],features["photo"]
    torch.testing.assert_close(q["000"],q["native"])
    torch.testing.assert_close(q["111"],q["lexical"])
    arrays = dict(class_id=ql.numpy(),source_id=src.cpu().numpy(),query_index=np.arange(len(ql)))
    hist,results = defaultdict(list),{}
    for i in range(0,len(ql),64):
        sl = slice(i,i+64)
        base = q["point"][sl] @ g["point"].T
        geometry = (base+q["visual"][sl] @ g["visual"].T)/2
        tests = {"B1":base}
        for j in range(8):
            k = f"{j:03b}"
            target = g["native" if k[0]=="0" else "lexical"]
            tests[k] = (q[k][sl] @ target.T)*geometry
        torch.testing.assert_close(tests["111"],model.scores({k:v[sl] for k,v in q.items()},g))
        for name,score in tests.items():
            ap = data.metric(score,ql[sl],gl,split,canonical=i%4096==0)
            diag = study.pilot.origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
            hist[name].append(torch.cat((ap,diag),1))
        if i%1024==0:
            print("evaluated",i,flush=True)
    for k,blocks in hist.items():
        x = arrays[k] = torch.cat(blocks).numpy()
        results[k] = study.summarize(x)
        print(k,results[k],flush=True)
    f = data.OUT/f"aligned-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(seed=42,device=torch.cuda.get_device_name(),
        plan=PLAN,split=split,queries=len(ql),photos=len(gl),coverage=coverage,classes=classes,anchors=0,
        k=601,beta=30,prior_beta=10,errors=errors,sources=sources(),commit=commit,branch=BRANCH,
        results=results,order=("reflection","local","prior"),columns=("AP","P",*study.pilot.origin.SINGLES),
        npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
