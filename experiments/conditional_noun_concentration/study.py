"""Does conditional agreement concentration distinguish a correct class at fixed overlap?"""

import argparse
from pathlib import Path
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from experiments.spatial_evidence_crossover import study
from tf_sbir import conditional_noun_concentration as model

ex, data = study.ex,study.data
BRANCH = "research/conditional-noun-concentration"
PLAN = ("From the fixed-source donor audit: does the conditional collision probability C "
        "of the product word posterior carry independent class evidence? Use complete "
        "official galleries. H1: true source wins against out-of-class photos with C more "
        "than half the time, but less often than against out-of-class sketch donors at "
        "fixed photo. H2: at matched W in each query, positives beat interpolated negatives "
        "on log C and log(C/Cy), averaging per query, on both splits. H3: requiring "
        "a second name agreement with the same label (WG*C) improves mean AP over WG, "
        "over WG*(1-C), and WG*Cy with no more misses overall. Full diagnostic only, "
        "no TU, no selection of a control. Record G and W, including all duplicate rows.")
GROUPS = ("all","sources","added")


@torch.inference_mode()
def run(split,commit):
    data.setup()
    ex.CACHE = Path("/kaggle/working/spatial-evidence-crossover/encoded")
    q,g,m = study.load(split)
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(data.base.CACHE,split)
    assert coverage==m["coverage"]
    src = ex.original.pilot.origin.previous.original.match(paths,ql,gl).cuda()
    target = gl.cuda()
    represented = torch.zeros(len(gl),device=target.device,dtype=torch.bool)
    represented[src] = True
    assert torch.equal(target[src],ql.cuda())
    pending = deque()
    pool = ThreadPoolExecutor(max_workers=2)
    hist,results = defaultdict(list),{}
    err = torch.zeros(4,device="cuda",dtype=torch.double)
    def collect():
        key, fut = pending.popleft()
        hist[key].append(fut.result())

    @torch.inference_mode()
    def measure(s,l,d,canonical):
        return torch.cat((data.metric(s,l,gl,split,canonical=canonical),d),1)

    p,y = q["law"][:,6].double(),g["law"][:,3].double()
    for i in range(0,len(ql),64):
        sl = slice(i,i+64)
        a,l = src[sl],ql[sl].cuda()
        kl = ex.prev.reflected_retrieval.gaussian.divergence(q["inverse"][sl],q["logdet"][sl],
                                                             g["covariance"],g["logdet"])
        geom = ((q["point"][sl]@g["point"].T+q["visual"][sl]@g["visual"].T)/2)*(-kl).exp()
        z = model.measures(p[sl],y,geom.double())
        assert z["w"].min()>0
        c = z["concentration"]
        own = z["own"]
        r = p[sl]*y[a]
        check = (r/r.sum(1,keepdim=True)).square().sum(1)
        err = torch.maximum(err,torch.stack((1/601-c.min(),c.max()-1,
                 (own-z["replicate"]-z["diffuse"]).abs().max(),
                 (check-c.gather(1,a[:,None])[:,0]).abs().max())))
        for name,keep in (("all",None),("sources",~represented[None]),("added",represented[None])):
            diag = model.paired_neighbours(z,l,target,keep)
            hist["match_"+name].append(diag.float().cpu())
        for key in model.KEYS:
            x = z[key]
            assert torch.isfinite(x).all()
            # C/Cy can exceed unity. Use its strictly increasing bounded representation.
            if key=="relative":
                x = x/(1+x)
            d = study.probe.compare(x,a,l,target,represented)
            other = l[:,None]!=target[None]
            value = x.gather(1,a[:,None])
            beat = (x<value).float()+.5*(x==value).float()
            negative = (beat*other).sum(1)/other.sum(1)
            score = x.float()
            standard = ex.original.pilot.origin.rows(score,a,l,target)
            controls = torch.stack((d[:,4],d[:,6],negative),1)
            diag = torch.cat((standard,controls),1).cpu()
            pending.append((key,pool.submit(measure,score.cpu(),ql[sl],diag,i%4096==0)))
            if len(pending)>=24:
                collect()
        if i%2048==0:
            print(split,i,err.tolist(),flush=True)
    while pending:
        collect()
    pool.shutdown()
    assert err.max()<1e-8
    arrays = dict(query_index=np.arange(len(ql)),class_id=ql.cpu().numpy(),source_id=src.cpu().numpy())
    for k in model.KEYS:
        z = arrays[k] = torch.cat(hist[k]).numpy()
        results[k] = dict(**ex.original.summarize(z[:,:9]),win=float(z[:,5].mean(dtype=float)))
        print(k,results[k],z[:,9:].mean(0,dtype=float),flush=True)
    for group in GROUPS:
        arrays["match_"+group] = torch.cat(hist["match_"+group]).numpy()
        print(group,arrays["match_"+group].mean(0,dtype=float)[:,1:6],flush=True)
    f = data.OUT/f"collision-{split}.npz"
    np.savez_compressed(f,**arrays)
    m["sources"].update(ex.original.common.sources(Path(__file__),Path(model.__file__),
                                                 Path(study.__file__),Path(study.model.__file__)))
    m.update(commit=commit,branch=BRANCH,design=PLAN,keys=model.KEYS,match=model.MATCH,
             groups=GROUPS,fields=model.FIELDS,errors=err.tolist(),results=results,
             columns=("AP","P",*ex.original.pilot.origin.SINGLES,"win_src","win_other","win_different"),
             npz_sha256=data.encode.sha(f))
    data.encode.write_json(f.with_suffix(".json"),m)
    print("ready",split,f.stat().st_size)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=("sketchy_1","sketchy_2"))
    parser.add_argument("commit")
    args = parser.parse_args()
    run(args.split,args.commit)
