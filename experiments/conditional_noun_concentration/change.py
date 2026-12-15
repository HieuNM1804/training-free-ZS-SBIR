"""A paired sign check at fixed WG, including the actual precision window."""

import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import numpy as np

from experiments.conditional_noun_concentration import study
from tf_sbir import prior_collision_change as model

data,ex = study.data,study.ex
PLAN = ("Pilot after reciprocal audit. Given fixed log W correct matches had lower log(C/Cy). "
        "H1: among positives bracketed by negatives at log WG, Cy-C is higher than the "
        "interpolated negative in the official precision region on each split. H2: "
        "WG(1+Cy-C) beats the reverse sign on AP and mean two-neighbour wins in this "
        "region. Also evaluate C-Cy directly against C, C/(C+Cy), and terms of both "
        "interventions. Main candidate WG(1+Cy-C). Full only if both pilot APs exceed "
        "75, mean AP beats WG, reverse and both single factors, mean within-class wins no "
        "lower and total misses no higher than WG. No alternative promoted. No TU.")
GROUPS = model.BINS


@torch.inference_mode()
def run(split,commit):
    data.setup()
    ex.CACHE = Path("/kaggle/working/spatial-evidence-crossover/encoded")
    q,g,m = study.study.load(split)
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    assert coverage==m["coverage"]
    all_ids = ex.original.probe.pilot(paths["sketch"])
    src = ex.original.pilot.origin.previous.original.match(paths,ql,gl)[all_ids].cuda()
    photos = gl.cuda()
    pending = deque()
    pool = ThreadPoolExecutor(max_workers=2)
    hist,results = defaultdict(list),{}
    err = torch.zeros(3,device="cuda",dtype=torch.double)
    def collect():
        key,future = pending.popleft()
        hist[key].append(future.result())

    @torch.inference_mode()
    def measure(s,l,d,canonical):
        return torch.cat((data.metric(s,l,gl,split,canonical=canonical),d),1)

    p,y = q["law"][:,6].double(),g["law"][:,3].double()
    for i in range(0,len(all_ids),32):
        sl = slice(i,i+32)
        ids = all_ids[sl]
        kl = ex.prev.reflected_retrieval.gaussian.divergence(q["inverse"][ids],q["logdet"][ids],
                                                             g["covariance"],g["logdet"])
        geom = ((q["point"][ids]@g["point"].T+q["visual"][ids]@g["visual"].T)/2)*(-kl).exp()
        z = study.model.measures(p[ids],y,geom.double())
        x = model.interventions(z)
        err = torch.maximum(err,torch.stack(((x["own"]-(x["release"]+x["concentrate"])/2).abs().max(),
            (x["release"]-x["no_shift"]-x["photo_average"]).abs().max(),
            (x["release"]-x["no_collision"]+x["raw"]).abs().max())))
        bracket = model.matched(x,z,ql[ids].cuda(),photos,100 if split=="sketchy_1" else 200)
        assert torch.isfinite(bracket).all()
        hist["brackets"].append(bracket.float().cpu())
        for key in model.KEYS:
            score = x[key].float()
            diag = ex.original.pilot.origin.rows(score,src[sl],ql[ids].cuda(),photos)
            pending.append((key,pool.submit(measure,score.cpu(),ql[ids],diag.cpu(),i%4096==0)))
            if len(pending)>=24:
                collect()
        if i%256==0:
            print(split,i,flush=True)
    while pending:
        collect()
    pool.shutdown()
    assert err.max()<1e-9
    arrays = dict(query_index=all_ids,class_id=ql[all_ids].numpy(),source_id=src.cpu().numpy(),
                  brackets=torch.cat(hist["brackets"]).numpy())
    for k in model.KEYS:
        v = arrays[k] = torch.cat(hist[k]).numpy()
        results[k] = dict(**ex.original.summarize(v),win=float(v[:,5].mean(dtype=float)))
        print(k,results[k],flush=True)
    f = data.OUT/f"change-{split}.npz"
    np.savez_compressed(f,**arrays)
    m["sources"].update(ex.original.common.sources(Path(__file__),Path(model.__file__),
                        Path(study.__file__),Path(study.model.__file__),Path(study.study.__file__),
                        Path(study.study.model.__file__)))
    m.update(commit=commit,branch=study.BRANCH,design=PLAN,keys=model.KEYS,fields=model.FIELDS,
             groups=GROUPS,panel=len(all_ids),errors=err.tolist(),results=results,
             columns=("AP","P",*ex.original.pilot.origin.SINGLES),npz_sha256=data.encode.sha(f))
    data.encode.write_json(f.with_suffix(".json"),m)
    print("ready",split,f.stat().st_size)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split,args.commit)
