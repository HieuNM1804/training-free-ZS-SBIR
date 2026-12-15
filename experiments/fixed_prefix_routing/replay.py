"""Re-evaluate the locked system and B1 with an explicit shared text bank."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.fixed_prefix_routing import study
from experiments.conditional_name_residual import replay as old
from tf_sbir import metrics, explicit_prompt_geometry as geo

data = old.data
SPLITS = ("sketchy_1","sketchy_2")
BRANCH = "research/fixed-prefix-routing"
PLAN = ("Protocol correction, not a search. Compare the historical and prescribed prompt "
        "banks using the same 601 public words and settings. Rebuild all B1 geometry and "
        "both text readouts for the prescribed bank, including local patch votes and "
        "conditional axes. Use reference B1 k=601 beta=30, frozen filters and conditional "
        "names on every original row. No change of hyperparameters or replacement "
        "method, even if another scores higher. Verify reconstructed historical B1 "
        "operators and per-image independence. Transfer these methods as a fixed "
        "protocol audit after both Sketchy replays and a separate hashed lock.")
COUNT = {"sketchy_1":(14179,17100),"sketchy_2":(12694,12552),"tuberlin":(2130,27262)}
TEXT = study.OUT/"text.json"
LOCK = study.OUT/"prompt-lock.json"


def sources():
    base = {**old.old.sources(),**old.study.sources()}
    files = (Path(__file__),Path(old.__file__),Path(old.api.__file__),Path(geo.__file__),
             Path(metrics.__file__),study.ROOT/"docs/results/beta30-text-baseline-v1/reference_query.py")
    return {**base,**{p.relative_to(study.ROOT).as_posix():study.sha(p) for p in files}}


def text():
    m = data.evaluate.read(TEXT)
    assert m["commit"]=="bc3d929d2d8deedeefde31d70b2f3ac44fb15cab" and m["plan"]==study.PLAN
    for p,h in m["sources"].items():
        assert study.sha(study.ROOT/p)==h
    path = study.CACHE/"text.pt"
    assert study.sha(path)==m["cache"]
    return torch.load(path,map_location="cuda",weights_only=True)["canonical"]


def freeze(commit):
    assert not LOCK.exists()
    hashes = {}
    for split in SPLITS:
        p = study.OUT/f"explicit-{split}.json"
        m = data.evaluate.read(p)
        assert m["commit"]==commit and m["plan"]==PLAN and m["sources"]==sources()
        assert m["split"]==split and m["text"]==study.sha(TEXT) and m["lock"] is None
        assert m["npz_sha256"]==study.sha(p.with_suffix(".npz"))
        hashes[p.name] = study.sha(p)
    study.write(LOCK,dict(commit=commit,plan=PLAN,sources=sources(),reports=hashes,text=study.sha(TEXT),
                          config="k601, beta30, prior10, 4096 original anchors, one template per domain"))
    print("lock",study.sha(LOCK),flush=True)


@torch.inference_mode()
def run(split,commit,lock=None):
    data.setup()
    study.setup()
    transfer = split=="tuberlin"
    if transfer:
        assert lock and study.sha(LOCK)==lock
        cfg = data.evaluate.read(LOCK)
        assert cfg["commit"]==commit and cfg["plan"]==PLAN and cfg["sources"]==sources()
        assert cfg["text"]==study.sha(TEXT)
        assert all(study.sha(study.OUT/p)==h for p,h in cfg["reports"].items())
    else:
        assert split in SPLITS and lock is None
    hashes = sources()
    pair = text()
    historical = torch.load(study.ASSET/"raw-text-bank.pt",map_location="cpu",weights_only=True)
    rebuilt = geo.rebuild(historical["source"],historical["target"])
    legacy = study.fusion.TextQuery(study.ASSET/"constants.pt")
    errors = dict(operators=geo.check_legacy(legacy,rebuilt))
    print("geometry",errors,flush=True)
    assert max(errors["operators"])<1e-5
    fresh = geo.rebuild(*pair)
    rawq,rawg,ql,gl,paths,classes,coverage = data.evaluate.load_split(old.cache,split)
    assert (len(ql),len(gl))==COUNT[split]
    historical_query = data.base.historical()
    before = historical_query(legacy,rawq["native"],601,30.)
    replay = historical_query(rebuilt,rawq["native"],601,30.)
    errors["query"] = float((before-replay).abs().max())
    print("B1 rebuilt",errors["query"],flush=True)
    assert errors["query"]<1e-5
    after = historical_query(fresh,rawq["native"],601,30.)
    arrays = dict(class_id=ql.numpy(),query_index=np.arange(len(ql)))
    if not transfer:
        src = old.study.original.pilot.origin.previous.original.match(paths,ql,gl)
        arrays["source_id"]=src.cpu().numpy()
    metric = (200,200) if split=="sketchy_2" else (0,100)
    results = {}
    def save(k,x):
        assert len(x)==len(ql) and torch.isfinite(x).all()
        v = arrays[k] = x.numpy()
        r = results[k] = dict(ap_p=(100*v[:,:2].mean(0,dtype=float)).tolist(),misses=int((v[:,1]==0).sum()))
        if v.shape[1]>2:
            r.update(source=int((v[:,-2]<11).sum()),within=int((v[:,-3]<11).sum()),win=float(v[:,5].mean(dtype=float)))
        print(split,k,r,flush=True)
    for k,z in (("bank_b1",before),("explicit_b1",after)):
        rows = metrics.cosine_rows(z,rawg["native"],batch_size=1)
        save(k,torch.cat(list(metrics.metric_batches(zip(rows,ql,strict=True),gl,*metric,workers=1))))
    ck = study.checkpoint()
    previous = old.api.ConditionalNameRetrieval(ck,data.base.REF/"anchors.pt",old.old.fixed_bank())
    model = geo.use(previous,pair,fresh)
    groups = {}
    for role in ("sketch","photo"):
        rows = paths[role]
        hist = defaultdict(list)
        for j,b in enumerate(old.old.batches(rows)):
            values = model.encode(b,role)
            if j==0:
                errors[role]=old.independent.verify_batch(model,rows[:len(b)],role,values)
            for k,v in values.items():
                hist[k].append(v)
            if j%128==0:
                print(role,j,errors[role],flush=True)
        groups[role] = {k:torch.cat(v) for k,v in hist.items()}
        assert all(len(v)==len(rows) and torch.isfinite(v).all() for v in groups[role].values())
    assert not any(p.requires_grad or p.grad is not None for p in model.reader.visual.parameters())
    q,g = groups["sketch"],groups["photo"]
    hist = defaultdict(list)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        query = {k:v[sl] for k,v in q.items()}
        for key,fn in (("explicit_filters",old.old.api.StaticPatchRetrieval.scores),
                       ("explicit_conditional",model.scores)):
            score = fn(query,g)
            assert torch.isfinite(score).all()
            ap = data.evaluate.evaluate_batch(list(zip(score.cpu(),ql[sl],strict=True)),gl,*metric)
            if not transfer:
                diag = old.study.original.pilot.origin.rows(score,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
                ap = torch.cat((ap,diag),1)
            hist[key].append(ap)
        if i%2048==0:
            print("evaluated",i,flush=True)
    for name,vs in hist.items():
        save(name,torch.cat(vs))
    f = study.OUT/f"explicit-{split}.npz"
    np.savez_compressed(f,**arrays)
    study.write(f.with_suffix(".json"),dict(split=split,queries=len(ql),photos=len(gl),classes=classes,plan=PLAN,
        coverage=coverage,seed=42,branch=BRANCH,commit=commit,bank=old.old.reflected_retrieval.BANK_SHA,anchors=4096,
        device=torch.cuda.get_device_name(),errors=errors,results=results,sources=hashes,lock=lock,text=study.sha(TEXT),
        npz_sha256=study.sha(f)))
    print("ready",split,f.stat().st_size,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze(sys.argv[2])
    else:
        run(*sys.argv[1:])
