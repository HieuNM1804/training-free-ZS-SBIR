"""Do the exact pairs fixed by redistribution already have enough discriminating information?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.cls_redistribution_control import study as ar
from tf_sbir import cls_ranking_mechanism as model
from tf_sbir import paired_domain_geometry,ranking_anova

data = ar.data
BRANCH = "research/cls-ranking-mechanism"
PLAN = ("All ordered pairs of distinct sources. Count transitions into correct independent "
        "retrieval from already correct assignments and wrong assignments, separating within "
        "and between classes. All pairing and scoring decompositions are diagnostics only. "
        "No ranking or descriptor uses another test query, labels, or test-set means.")
TAGS = ("cls_original","cls_redistributed","cls_static","patch_redistributed","patch_static")
EDGES = ((TAGS[0],TAGS[1]),(TAGS[1],TAGS[2]),(TAGS[2],TAGS[4]),(TAGS[3],TAGS[4]),(TAGS[0],TAGS[4]))


def sources():
    return {**ar.sources(),**ar.earlier.pilot.common.sources(Path(__file__),Path(model.__file__),
            Path(paired_domain_geometry.__file__),Path(ranking_anova.__file__))}


@torch.inference_mode()
def run(split,commit):
    data.setup()
    q,g,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    reader = ar.earlier.pilot.common.capture.reader()
    out,errors = [],[]
    for i,batch in enumerate(ar.earlier.batches(paths["sketch"]+paths["photo"])):
        _,seq = ar.earlier.model.trace(reader,batch)
        y,err = ar.model.outputs(reader,seq)
        out.append(y[[ar.model.KEYS.index(k) for k in TAGS]])
        errors.append(err)
        if i%96==0:
            print("features",i,flush=True)
    v = torch.cat(out,1)
    del out
    n = len(ql)
    peak = torch.stack(errors).max()
    assert torch.isfinite(v).all() and peak<1e-5
    assert not any(p.requires_grad or p.grad is not None for p in reader.visual.parameters())
    replay = float((v[0]-torch.cat((q["native"],g["native"]))).abs().max())
    assert replay<1e-4
    src = ar.earlier.pilot.origin.previous.original.match(paths,ql,gl)
    features = {name:(z[:n],z[n:]) for name,z in zip(TAGS,v,strict=True)}
    arrays = dict(query_index=np.arange(n),class_id=ql.numpy(),source_id=src.cpu().numpy())
    energy = {}
    for name,(a,b) in features.items():
        parts = ranking_anova.energies(a,b,ql.cuda(),src,{})
        energy[name] = {k:float(x.mean()) for k,x in parts.items()}
    print("pairs",flush=True)
    results,counts = model.analyze(features,src,ql.cuda(),EDGES)
    arrays["counts"] = counts.cpu().numpy().astype(np.int32)
    avg = {}
    for name,rows in results.items():
        mean = (rows*counts[:,:,None]).sum(0)/counts.sum(0)[:,None]
        avg[name] = mean.tolist()
        arrays[name] = rows.cpu().numpy()
        print(name,np.round(avg[name],5),flush=True)
    f = data.OUT/f"pairs-{split}.npz"
    np.savez_compressed(f,**arrays)
    data.encode.write_json(f.with_suffix(".json"),dict(split=split,classes=classes,queries=n,photos=len(gl),
        coverage=coverage,device=torch.cuda.get_device_name(),seed=42,anchors=0,commit=commit,branch=BRANCH,
        sources=sources(),plan=PLAN,means=avg,error=float(peak),replay=replay,counts=counts.sum(0).tolist(),
        columns=model.NAMES,cross=model.COLUMNS,energies=energy,edges=EDGES,npz_sha256=data.encode.sha(f)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=data.SPLITS)
    p.add_argument("commit")
    args=p.parse_args()
    run(args.split,args.commit)
