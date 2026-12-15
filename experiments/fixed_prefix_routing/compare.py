"""Paired controls for the scientific attribution of the locked method's gain."""

from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch

from experiments.fixed_prefix_routing import replay as ref


data,study,old = ref.data,ref.study,ref.old
OUT = study.OUT
LOCK = OUT/"comparison-lock.json"
PLAN = ("Post hoc strength audit after the protocol correction. Do not select a new method. "
        "Hold fixed both prescribed prompts, k=601, beta=30 and prior beta=10. Score raw lexical "
        "overlap W0, B1 times W0, cross raw vs local lexical agreement with B1 vs full "
        "nonlexical score, replace the fixed read with the previous visual reader only, and "
        "reproduce both locked endpoints. Main contrasts: full vs B1, W0, B1 times W0; "
        "fixed vs preceding visual read; conditional vs fixed. Aggregate AP with equal protocol "
        "weights and shared Sketchy class resampling. Report nominal and simultaneous intervals. "
        "No further tuning or switch of the candidate, even for a stronger control. "
        "TU comparison only after separate lock, TU has previously been observed.")
KEYS = ("b1","raw","product","local_text","raw_geometry","previous","filters","full")


def signed():
    return {**ref.sources(),Path(__file__).relative_to(study.ROOT).as_posix():study.sha(Path(__file__))}


def freeze(commit):
    assert not LOCK.exists()
    checks = {}
    for s in ref.SPLITS:
        f = OUT/f"compare-{s}.json"
        p = data.evaluate.read(f)
        assert p["sources"]==signed() and p["commit"]==commit and p["plan"]==PLAN
        assert study.sha(f.with_suffix(".npz"))==p["npz_sha256"]
        assert p["reference"]==study.sha(OUT/f"explicit-{s}.json")
        checks[f.name] = study.sha(f)
    study.write(LOCK,dict(replay_lock=study.sha(ref.LOCK),plan=PLAN,commit=commit,sources=signed(),reports=checks))
    print("lock",study.sha(LOCK),flush=True)


@torch.inference_mode()
def run(s,commit,lock=None):
    data.setup()
    transfer = s=="tuberlin"
    hashes = signed()
    assert study.sha(ref.LOCK)=="03770081bfc0d9da556676d0c1a5056062c0b2b4ed256ccabfa57344eddf0aa3"
    if transfer:
        assert lock and lock==study.sha(LOCK)
        cfg = data.evaluate.read(LOCK)
        assert cfg["sources"]==hashes and cfg["commit"]==commit and cfg["plan"]==PLAN
        assert cfg["replay_lock"]==study.sha(ref.LOCK)
        assert all(study.sha(OUT/k)==v for k,v in cfg["reports"].items())
    else:
        assert s in ref.SPLITS and lock is None
    source = OUT/f"explicit-{s}.json"
    m = data.evaluate.read(source)
    assert study.sha(source.with_suffix(".npz"))==m["npz_sha256"]
    assert m["sources"]==ref.sources() and m["plan"]==ref.PLAN and m["text"]==study.sha(ref.TEXT)
    rawq,rawg,ql,gl,paths,classes,coverage = data.evaluate.load_split(old.cache,s)
    assert coverage==m["coverage"] and classes==m["classes"]
    pair = ref.text()
    fresh = ref.geo.rebuild(*pair)
    base = data.base.historical()(fresh,rawq["native"],601,30.)
    photos = rawg["native"]
    p0 = (100*(rawq["native"]@pair[0].T)).softmax(1)
    y0 = (100*(photos@pair[1].T)).softmax(1)
    original = old.api.ConditionalNameRetrieval(study.checkpoint(),data.base.REF/"anchors.pt",old.old.fixed_bank())
    model = ref.geo.use(original,pair,fresh)
    arrays = dict(class_id=ql.numpy(),query_index=np.arange(len(ql)))
    if not transfer:
        src = old.study.original.pilot.origin.previous.original.match(paths,ql,gl).cuda()
        arrays["source_id"] = src.cpu().numpy()
    by_role = {}
    for role in ("sketch","photo"):
        rows = paths[role]
        hist = defaultdict(list)
        for j,b in enumerate(old.old.batches(rows)):
            values = model.encode(b,role)
            for k,v in values.items():
                hist[k].append(v)
            if j%160==0:
                print(role,j,flush=True)
        by_role[role] = {k:torch.cat(v) for k,v in hist.items()}
        assert all(len(v)==len(rows) and torch.isfinite(v).all() for v in by_role[role].values())
    assert not any(p.requires_grad or p.grad is not None for p in model.reader.visual.parameters())
    q,g = by_role["sketch"],by_role["photo"]
    hist,results = defaultdict(list),{}
    pool = ThreadPoolExecutor(max_workers=2)
    pending = deque()
    def collect():
        key,future = pending.popleft()
        hist[key].append(future.result())
    @torch.inference_mode()
    def measure(x,l,d,canonical):
        part = data.metric(x,l,gl,s,canonical=canonical)
        return torch.cat((part,d),1) if d is not None else part
    for i in range(0,len(ql),64):
        sl = slice(i,i+64)
        query = {k:v[sl] for k,v in q.items()}
        b1 = base[sl]@photos.T
        raw = p0[sl]@y0.T
        local = query["lexical"]@g["lexical"].T
        metric = old.old.api.StaticPatchRetrieval.scores
        fixed = metric(query,g)
        scores = dict(b1=b1,raw=raw,product=raw*b1,local_text=local*b1,
            raw_geometry=metric(dict(query,lexical=p0[sl]),dict(g,lexical=y0)),
            previous=metric(dict(query,visual=query["original_visual"]),dict(g,visual=g["original_visual"])),
            filters=fixed,full=model.scores(query,g))
        assert tuple(scores)==KEYS
        for k,x in scores.items():
            assert torch.isfinite(x).all()
            diagnostic = None
            if not transfer:
                diagnostic = old.study.original.pilot.origin.rows(x,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
            pending.append((k,pool.submit(measure,x.cpu(),ql[sl],diagnostic,i%4096==0)))
            if len(pending)>=20:
                collect()
        if i%2048==0:
            print("evaluated",i,flush=True)
    while pending:
        collect()
    pool.shutdown()
    with np.load(source.with_suffix(".npz")) as z:
        for k in KEYS:
            x = arrays[k] = torch.cat(hist[k]).numpy()
            r = results[k] = dict(ap_p=(100*x[:,:2].mean(0,dtype=float)).tolist(),misses=int((x[:,1]==0).sum()))
            if not transfer:
                r.update(source=int((x[:,7]<11).sum()),win=float(x[:,5].mean(dtype=float)))
            if k in ("b1","filters","full"):
                label = dict(b1="explicit_b1",filters="explicit_filters",full="explicit_conditional")[k]
                delta = abs(x[:,:2].astype(float)-z[label][:,:2])
                r.update(mean_error=delta.mean(0).tolist(),max_error=delta.max(0).tolist())
            print(k,r,flush=True)
    f = OUT/f"compare-{s}.npz"
    np.savez_compressed(f,**arrays)
    meta = {k:m[k] for k in ("classes","coverage","seed","split","queries","photos","anchors","bank","branch","text")}
    meta.update(commit=commit,sources=hashes,reference=study.sha(source),lock=lock,results=results,
                plan=PLAN,device=torch.cuda.get_device_name(),keys=KEYS,npz_sha256=study.sha(f))
    study.write(f.with_suffix(".json"),meta)
    print(s,"ready",f.stat().st_size,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze(sys.argv[2])
    else:
        run(*sys.argv[1:])
