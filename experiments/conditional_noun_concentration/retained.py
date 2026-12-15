"""Mass preserved by lexical agreement relative to the unconditioned photo law."""

import argparse
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.conditional_noun_concentration import study
from tf_sbir import retained_name_mass as model


ex, data = study.ex,study.data
PLAN = ("After conditional concentration, test agreement mass retained against the photo prior. "
        "At comparable W correct photos have lower C/Cy. Test the hypothesis that a word "
        "match which changes y relies on a fragile part of the photo distribution. "
        "Primary W*(1-TV(y,r)), r=p*y/W. Compare moved mass, reverse, histogram intersection "
        "between p and y, squared Bhattacharyya, repeated collision, rank-paired spectrum, "
        "permuted photo names, unconditioned squared affinity and photo concentration. "
        "Require both pilot AP >75 and equal-split mean AP above WG, rank control, "
        "scrambled and reverse, more within-class wins on average than WG and no more "
        "misses overall. No alternatives promoted. Full must beat conditional-name mean "
        "AP before independent pixel replay, TU requires a separate lock.")


def sources():
    return {**ex.sources(),**ex.original.common.sources(Path(__file__),Path(model.__file__),
            Path(study.__file__),Path(study.model.__file__),Path(study.study.__file__),
            Path(study.study.model.__file__))}


@torch.inference_mode()
def run(split,commit,phase):
    data.setup()
    ex.CACHE = Path("/kaggle/working/spatial-evidence-crossover/encoded")
    q,g,m = study.study.load(split)
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    assert coverage==m["coverage"]
    ids = ex.original.probe.pilot(paths["sketch"]) if phase=="pilot" else np.arange(len(ql))
    src = ex.original.pilot.origin.previous.original.match(paths,ql,gl)[ids].cuda()
    pool = ThreadPoolExecutor(max_workers=2)
    pending = deque()
    hist,results = defaultdict(list),{}
    wrong = torch.randperm(601,generator=torch.Generator().manual_seed(42)).cuda()
    maxerr = torch.zeros(5,dtype=torch.float64,device="cuda")
    p,y = q["law"][ids,6].double(),g["law"][:,3].double()
    p,y = [v/v.sum(1,keepdim=True) for v in (p,y)]

    def collect():
        key,future = pending.popleft()
        hist[key].append(future.result())

    @torch.inference_mode()
    def measure(s,l,d,canonical):
        return torch.cat((data.metric(s,l,gl,split,canonical=canonical),d),1)

    for i in range(0,len(ids),32):
        sl = slice(i,i+32)
        key_ids = ids[sl]
        kl = ex.prev.reflected_retrieval.gaussian.divergence(q["inverse"][key_ids],q["logdet"][key_ids],
                                                             g["covariance"],g["logdet"])
        geom = ((q["point"][key_ids]@g["point"].T+q["visual"][key_ids]@g["visual"].T)/2)*(-kl).exp()
        blocks = defaultdict(list)
        for j in range(0,len(gl),512):
            ix = slice(j,j+512)
            z,err,audit = model.table(p[sl],y[ix],geom[:,ix].double(),wrong)
            maxerr = torch.maximum(maxerr,err)
            for key,v in z.items():
                blocks[key].append(v.float())
            blocks["audit"].append(audit.float())
        diag = torch.cat(blocks["audit"],1)
        direct = diag[torch.arange(len(diag),device=src.device),src[sl]]
        hist["direct"].append(direct.cpu())
        labels = ql[key_ids]
        for key in model.KEYS:
            score = torch.cat(blocks[key],1)
            assert torch.isfinite(score).all()
            d = ex.original.pilot.origin.rows(score,src[sl],labels.cuda(),gl.cuda())
            pending.append((key,pool.submit(measure,score.cpu(),labels,d.cpu(),i%4096==0)))
            if len(pending)>=26:
                collect()
        if i%256==0:
            print(split,i,maxerr.tolist(),flush=True)
    while pending:
        collect()
    pool.shutdown()
    assert maxerr.max()<1e-9
    arrays = dict(query_index=ids, class_id=ql[ids].numpy(),source_id=src.cpu().numpy(),
                  direct=torch.cat(hist["direct"]).numpy())
    for key in model.KEYS:
        z = arrays[key] = torch.cat(hist[key]).numpy()
        results[key] = dict(**ex.original.summarize(z),win=float(z[:,5].mean(dtype=float)))
        print(key,results[key],flush=True)
    f = data.OUT/f"retained-{phase}-{split}.npz"
    np.savez_compressed(f,**arrays)
    m.update(commit=commit,sources=sources(),branch=study.BRANCH,design=PLAN,keys=model.KEYS,
             fields=model.FIELDS,phase=phase,panel=len(ids),errors=maxerr.tolist(),results=results,
             columns=("AP","P",*ex.original.pilot.origin.SINGLES),npz_sha256=data.encode.sha(f))
    data.encode.write_json(f.with_suffix(".json"),m)
    print("ready",split,f.stat().st_size)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("commit")
    parser.add_argument("--phase",choices=("pilot","full"),default="pilot")
    args = parser.parse_args()
    run(args.split,args.commit,args.phase)
