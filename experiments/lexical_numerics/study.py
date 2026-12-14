"""Check the exact locked word calculation against its log-space expression on all original sketches."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.static_patch_read import study
from experiments.last_query_specificity import study as previous
from experiments.layernorm_fiber import routes
from tf_sbir import local_without_anchors as api
from tf_sbir import stable_lexical as model
from tf_sbir import local_agreement_retrieval as original

data = study.data
BRANCH = "research/lexical-numerics"
PLAN = ("No method selection or rankings. Test every sketch under the released probability-space "
        "and mathematically equivalent log-space calculations, including no prior and no reflection. "
        "Quantify lost normalization and maximum absolute errors per original query.")
COLUMNS = ("mass_error","max_delta","tv","positive_support","max_word_change","cos_uv","shift_range")


def sources():
    return {**study.sources(),**previous.sources(),**study.common.sources(
        Path(__file__),Path(model.__file__),Path(api.__file__),Path(original.__file__),Path(routes.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    ck = next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader = api.LocalWithoutAnchors(ck)
    output = []
    for i,batch in enumerate(previous.batches(paths["sketch"])):
        u,v,delta,values,_ = reader._features(batch)
        size = delta.norm(dim=2)
        total = size.sum(1,keepdim=True)
        assert total.min()>0
        mass = size/total
        checks = []
        for z in (u,v):
            prior = api.NounMatch.prior(reader,z,601,10).float()
            for p in (torch.ones_like(prior),prior):
                args = (u,z,p,mass,total,values,reader.draw)
                direct = original.local_agreement(*args)
                stable = model.log_agreement(*args)
                assert torch.isfinite(stable).all() and torch.isfinite(direct).all()
                diff = (direct-stable).abs()
                shift = 100*((z-u) @ reader.draw.T)
                checks.append(torch.stack(((direct.sum(1)-1).abs(),diff.max(1).values,.5*diff.sum(1),
                    (direct>0).sum(1).float(),(stable.argmax(1)!=direct.argmax(1)).float(),F.cosine_similarity(u,z),
                    shift.amax(1)-shift.amin(1)),1))
        output.append(torch.stack(checks,dim=1).cpu())
        if i%64==0:
            print(i,flush=True)
    x = torch.cat(output)
    assert x.shape==(len(ql),4,len(COLUMNS))
    assert not any(p.requires_grad or p.grad is not None for p in reader.reader.visual.parameters())
    f = data.OUT/f"numeric-{split}.npz"
    np.savez_compressed(f,stats=x.numpy(),query_index=np.arange(len(ql)),class_id=ql.numpy())
    data.encode.write_json(f.with_suffix(".json"),dict(seed=42,device=torch.cuda.get_device_name(),
        plan=PLAN,split=split,queries=len(ql),photos=len(gl),coverage=coverage,classes=classes,
        branch=BRANCH,sources=sources(),commit=commit,columns=COLUMNS,conditions=["none","prior","reflect","both"],
        maximum=x.amax(0).tolist(),minimum=x.amin(0).tolist(),npz_sha256=data.encode.sha(f)))
    print(split,"max",x.amax(0),"min",x.amin(0),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split",choices=(*data.SPLITS,"tuberlin"))
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
