"""All-row validation of the pre-LN shift, including matched B1 and simple controls."""

import sys
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.nn import functional as F
import numpy as np

from experiments.affine_prompt_residual import pilot


old,data,ref,study = pilot.old,pilot.data,pilot.ref,pilot.study
OUT = data.OUT
PLAN = ("Both pilots passed, mean dAP 0.156, misses unchanged, source hits unchanged. "
        "Test the same candidate on every row, no parameter changes. Evaluate B1, "
        "raw word overlap and their product with the same explicit or shifted bank. "
        "Verify held-out sources not represented among pilot sketches. Advance to a "
        "locked TU comparison only for mean AP above the canonical full system, "
        "shared and shuffle controls, each AP >75, nonnegative mean effect on "
        "nonpilot sources (AP), no more complete misses, no reduction of average "
        "within-class win probability and mean gain over both B1 variants of at "
        "least 4 points. No switching to other configurations.")
BASES = ("canonical","specific")
KEYS = list(pilot.KEYS)+[k+"_"+t for k in BASES for t in ("b1","raw","product")]


def sources():
    return {**pilot.sources(),Path(__file__).relative_to(data.ROOT).as_posix():study.study.sha(Path(__file__))}


def check_pilot():
    inputs,rows = {},[]
    for s in ref.SPLITS:
        f = OUT/f"pilot-{s}.json"
        v = data.evaluate.read(f)
        assert v["sources"]==pilot.sources() and v["plan"]==pilot.PLAN
        assert v["commit"]=="9c40788c81279e60a81fb632fc7d52f2b003a4d2"
        assert v["npz_sha256"]==study.study.sha(f.with_suffix(".npz"))
        inputs[s] = study.study.sha(f)
        rows.append(v["results"])
    def ap(k):
        return np.mean([r[k]["ap_p"][0] for r in rows])
    assert all(r["specific"]["ap_p"][0]>75 for r in rows)
    assert ap("specific")>max(ap(k) for k in ("canonical","shared","shuffle"))
    for k,sign in (("win",1),("misses",-1)):
        assert sign*sum(r["specific"][k]-r["canonical"][k] for r in rows)>=0
    return inputs


@torch.inference_mode()
def run(s,commit):
    assert s in ref.SPLITS
    data.setup()
    inputs = check_pilot()
    tables,_,_,_,err,base = study.recover()
    model = old.api.ConditionalNameRetrieval(study.study.checkpoint(),data.base.REF/"anchors.pt",old.old.fixed_bank())
    banks = dict(canonical=base,specific=tables[2].float(),shared=tables[1].float(),shuffle=tables[3].float())
    geometry = {k:ref.geo.rebuild(*v) for k,v in banks.items()}
    route = {}
    for k in pilot.KEYS:
        names = "canonical" if k=="only_b1" else "specific" if k=="only_lexical" else k
        basis = "canonical" if k=="only_lexical" else "specific" if k=="only_b1" else k
        route[k] = ref.geo.use(model,banks[names],geometry[basis])
    rawq,rawg,ql,gl,paths,classes,coverage = data.evaluate.load_split(old.cache,s)
    src = old.study.original.pilot.origin.previous.original.match(paths,ql,gl).cuda()
    q = pilot.capture(model,paths["sketch"],"sketch",route)
    g = pilot.capture(model,paths["photo"],"photo",route)
    print("encoded",s,flush=True)
    assert not any(t.requires_grad or t.grad is not None for t in model.reader.visual.parameters())
    arrays = dict(class_id=ql.numpy(),query_index=np.arange(len(ql)),source_id=src.cpu().numpy())
    results,hist = {},defaultdict(list)
    pq = {k:pilot.pick(q,k,route[k],"sketch") for k in pilot.KEYS}
    pg = {k:pilot.pick(g,k,route[k],"photo") for k in pilot.KEYS}
    query = data.base.historical()
    rgb = rawg["native"]
    simple = {k:(query(geometry[k],rawq["native"],601,30.),
                 (100*(rawq["native"]@banks[k][0].T)).softmax(1),
                 (100*(rgb@banks[k][1].T)).softmax(1)) for k in BASES}
    pending = deque()
    pool = ThreadPoolExecutor(max_workers=2)
    def collect():
        k,future = pending.popleft()
        hist[k].append(future.result())
    @torch.inference_mode()
    def measure(x,l,d,direct):
        return torch.cat((data.metric(x,l,gl,s,canonical=direct),d),1)
    for i in range(0,len(ql),64):
        sl = slice(i,i+64)
        scores = {k:model.scores({n:y[sl] for n,y in pq[k].items()},pg[k]) for k in pilot.KEYS}
        for k,(text,p,y) in simple.items():
            b1 = text[sl]@rgb.T
            w = p[sl]@y.T
            scores[k+"_b1"] = b1
            scores[k+"_raw"] = w
            scores[k+"_product"] = b1*w
        assert list(scores)==KEYS
        for k,x in scores.items():
            diag = old.study.original.pilot.origin.rows(x,src[sl],ql[sl].cuda(),gl.cuda())
            pending.append((k,pool.submit(measure,x.cpu(),ql[sl],diag.cpu(),i%4096==0)))
            if len(pending)>=24:
                collect()
        if i%2048==0:
            print(s,i,flush=True)
    while pending:
        collect()
    pool.shutdown()
    with np.load(OUT/f"pilot-{s}.npz") as z:
        arrays["nonpilot"] = mask = ~np.isin(arrays["source_id"],z["source_id"])
        assert not mask[z["query_index"]].any() and np.bincount(arrays["class_id"][mask]).min()>0
        for k in KEYS:
            x = arrays[k] = torch.cat(hist[k]).numpy()
            assert np.isfinite(x).all()
            r = results[k] = dict(**old.study.original.summarize(x),win=float(x[:,5].mean(dtype=float)),
                                  nonpilot=float(x[mask,0].mean(dtype=float)*100))
            if k in pilot.KEYS:
                err_ap = abs(x[z["query_index"],:2]-z[k][:,:2])
                r.update(replay_mean=err_ap.mean(0,dtype=float).tolist(),replay_max=err_ap.max(0).tolist())
            print(k,r,flush=True)
    f = OUT/f"full-{s}.npz"
    np.savez_compressed(f,**arrays)
    prior = data.evaluate.read(study.PREVIOUS/f"results/explicit-{s}.json")
    assert prior["coverage"]==coverage and prior["classes"]==classes
    meta = {k:prior[k] for k in ("text","classes","split","seed","coverage","photos","queries","anchors","bank")}
    meta.update(commit=commit,branch="research/affine-prompt-residual",plan=PLAN,keys=KEYS,sources=sources(),
                results=results,inputs=inputs,endpoint_error=err,device=torch.cuda.get_device_name(),
                npz_sha256=study.study.sha(f))
    study.study.write(f.with_suffix(".json"),meta)
    print("ready",s,f.stat().st_size,flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
