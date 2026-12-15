"""Measure both retrieval directions on all ordered source pairs with equal source weight."""

import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from experiments.conditional_noun_concentration import study
from tf_sbir import conditional_noun_concentration as metric
from tf_sbir import reciprocal_word_decomposition as model
from tf_sbir.text_visual_fusion import TextQuery

ex,data = study.ex,study.data
PLAN = ("Fixed-photo donor and gallery tests had different competitor sets. Use the same "
        "ordered pair of sketch-source pairs for row and column retrieval. Weight every "
        "physical source equally, then every redraw within its group equally. Mean margin "
        "and forced assignment agree exactly by construction. H1: a larger reverse than "
        "forward collision win rate persists across classes at fixed opponent set. H2: "
        "collision row gaps have a larger squared common-photo component than the reverse "
        "common-sketch term. H3: dividing by photo concentration narrows the between-class "
        "win gap while leaving reverse rankings unchanged. Include subtraction, W, B1, G, "
        "WG and replicated-name controls. No method selection, TU or parameter search.")


@torch.inference_mode()
def run(split,commit):
    data.setup()
    ex.CACHE = Path("/kaggle/working/spatial-evidence-crossover/encoded")
    q,g,m = study.study.load(split)
    nq,ng,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    assert coverage==m["coverage"]
    src = ex.original.pilot.origin.previous.original.match(paths,ql,gl).cuda()
    photos,source,count = torch.unique(src,return_inverse=True,return_counts=True)
    labels = ql.cuda()
    assert torch.equal(gl.cuda()[photos[source]],labels)
    p,y = q["law"][:,6].double(),g["law"][photos,3].double()
    b1 = data.base.historical()(TextQuery(data.ROOT/"baselines/text601_k8_sum/constants.pt"),nq["native"],601,30)
    hist = defaultdict(list)
    for i in range(0,len(ql),128):
        sl = slice(i,i+128)
        kl = ex.prev.reflected_retrieval.gaussian.divergence(q["inverse"][sl],q["logdet"][sl],
                                                             g["covariance"][photos],g["logdet"][photos])
        geom = ((q["point"][sl]@g["point"][photos].T+q["visual"][sl]@g["visual"][photos].T)/2)*(-kl).exp()
        z = metric.measures(p[sl],y,geom.double())
        z.update(b1=b1[sl].double()@ng["native"][photos].double().T,collision=z["concentration"],
                 ccenter=model.centered(y,z["concentration"]))
        for key in model.KEYS:
            hist[key].append(z[key].contiguous())
    arrays = dict(query_index=np.arange(len(ql)),class_id=ql.cpu().numpy(),source_id=src.cpu().numpy())
    for key in model.KEYS:
        z = torch.cat(hist.pop(key))
        parts = []
        for i in range(0,len(ql),128):
            rows = torch.arange(i,min(i+128,len(ql)),device=src.device)
            panels = model.opponent(rows,labels,source,count[source])
            parts.append(model.measure(z,rows,source,*panels))
        z = torch.cat(parts)
        print(split,key,((z/count[source,None,None]).sum(0)/len(photos))[:,:8].cpu().tolist(),flush=True)
        arrays[key] = z.float().cpu().numpy()
    f = data.OUT/f"reciprocal-{split}.npz"
    np.savez_compressed(f,**arrays)
    m["sources"].update(ex.original.common.sources(Path(__file__),Path(model.__file__),
                            Path(study.__file__),Path(metric.__file__),Path(study.study.__file__),
                            Path(study.study.model.__file__)))
    m.update(commit=commit,branch=study.BRANCH,design=PLAN,keys=model.KEYS,fields=model.FIELDS,
             groups=("same","different"),npz_sha256=data.encode.sha(f))
    data.encode.write_json(f.with_suffix(".json"),m)
    print("ready",split,f.stat().st_size)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split,args.commit)
