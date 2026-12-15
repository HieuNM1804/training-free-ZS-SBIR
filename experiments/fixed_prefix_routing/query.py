"""What does fixing Q add beyond suppressing the visual self-edge?"""

from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from experiments.fixed_prefix_routing import compare
from tf_sbir import static_patch_read as reads, single_noun


study,data,old,ref = compare.study,compare.data,compare.old,compare.ref
PLAN = ("Complementary attribution after inspecting the historic ablation. Re-evaluate the "
        "same 2x2 visual read with the prescribed prompts, conditional formula and original "
        "photos. Estimate the incremental change of substituting input CLS Q at fixed "
        "patch-only normalization. Control for the self-edge factor in both orders, "
        "recompute each visual whitening on exactly the same seen anchors, and compare "
        "every query with the archived image-only ablation. No new method or selection.")
OUT = study.OUT
KEYS = ("native","conditional","initial","static")
LOCK = OUT/"read-lock.json"


def sources():
    return {**compare.signed(),**{p.relative_to(study.ROOT).as_posix():study.sha(p) for p in
                                  (Path(__file__),Path(reads.__file__),Path(single_noun.__file__))}}


def freeze(commit):
    assert not LOCK.exists()
    files = {}
    for name in ref.SPLITS:
        f = OUT/f"read-{name}.json"
        m = data.evaluate.read(f)
        assert m["commit"]==commit and m["plan"]==PLAN and m["sources"]==sources()
        assert m["npz_sha256"]==study.sha(f.with_suffix(".npz"))
        files[f.name] = study.sha(f)
    study.write(LOCK,dict(commit=commit,plan=PLAN,sources=sources(),reports=files,prior=study.sha(ref.LOCK)))
    print("lock",study.sha(LOCK),flush=True)


@torch.inference_mode()
def run(s,commit,lock=None):
    data.setup()
    hashes = sources()
    if s=="tuberlin":
        assert lock and lock==study.sha(LOCK)
        cfg = data.evaluate.read(LOCK)
        assert cfg["sources"]==hashes and cfg["commit"]==commit and cfg["plan"]==PLAN
        assert cfg["prior"]==study.sha(ref.LOCK)
        assert all(study.sha(OUT/k)==v for k,v in cfg["reports"].items())
    else:
        assert s in ref.SPLITS and lock is None
    pair = ref.text()
    reference = OUT/f"explicit-{s}.json"
    meta = data.evaluate.read(reference)
    assert meta["text"]==study.sha(ref.TEXT) and meta["sources"]==ref.sources()
    assert meta["npz_sha256"]==study.sha(reference.with_suffix(".npz"))
    _,_,ql,gl,paths,classes,coverage = data.evaluate.load_split(old.cache,s)
    assert classes==meta["classes"] and coverage==meta["coverage"]
    ck = study.checkpoint()
    base = old.api.ConditionalNameRetrieval(ck,data.base.REF/"anchors.pt",old.old.fixed_bank())
    model = ref.geo.use(base,pair,ref.geo.rebuild(*pair))
    # All four candidate features come from the same sequence the original weights see.
    records = []
    peak = torch.zeros((),device="cuda")
    def tap(block,args,y):
        result,err = reads.comparisons(model.reader,y,model.filters)
        records.append(result)
        peak.copy_(torch.maximum(peak,err))
    handle = model.reader.blocks[-2].register_forward_hook(tap)
    by_role = {}
    largest = 0.
    try:
        anchors = []
        for names,images in old.old.fixed_bank():
            model.reader(images)
            assert len(records)==1
            anchors.append(records.pop().cpu())
        anchors = torch.cat(anchors,1)
        assert anchors.shape==(4,4096,512)
        moments = [single_noun.geometry(a)[:2] for a in anchors]
        for role in ("sketch","photo"):
            hist = defaultdict(list)
            for i,pixels in enumerate(old.old.batches(paths[role])):
                v = model.encode(pixels,role)
                assert len(records)==1
                geometry = records.pop()
                for k,z,(mu,white) in zip(KEYS,geometry,moments,strict=True):
                    v[k] = F.normalize((z-mu)@white,dim=1)
                largest = max(largest,float((v["static"]-v["visual"]).abs().max()))
                for k,z in v.items():
                    hist[k].append(z)
                if i%160==0:
                    print(role,i,largest,flush=True)
            by_role[role] = {k:torch.cat(v) for k,v in hist.items()}
    finally:
        handle.remove()
    assert largest<1e-5 and peak.item()<1e-4
    q,g = by_role["sketch"],by_role["photo"]
    assert not any(p.requires_grad or p.grad is not None for p in model.reader.visual.parameters())
    arrays = dict(query_index=np.arange(len(ql)),class_id=ql.numpy())
    if s!="tuberlin":
        src = old.study.original.pilot.origin.previous.original.match(paths,ql,gl).cuda()
        arrays["source_id"] = src.cpu().numpy()
    pending = deque()
    pool = ThreadPoolExecutor(max_workers=2)
    hist,results = defaultdict(list),{}
    def collect():
        k,j = pending.popleft()
        hist[k].append(j.result())
    @torch.inference_mode()
    def measure(x,l,z,canonical):
        a = data.metric(x,l,gl,s,canonical=canonical)
        return a if z is None else torch.cat((a,z),1)
    for i in range(0,len(ql),64):
        sl = slice(i,i+64)
        query = {k:v[sl] for k,v in q.items()}
        for k in KEYS:
            a,b = dict(query,visual=query[k]),dict(g,visual=g[k])
            scores = (("visual",a[k]@b[k].T),("full",model.scores(a,b)))
            for arm,x in scores:
                assert torch.isfinite(x).all()
                diag = None
                if s!="tuberlin":
                    diag = old.study.original.pilot.origin.rows(x,src[sl],ql[sl].cuda(),gl.cuda()).cpu()
                pending.append((arm+"_"+k,pool.submit(measure,x.cpu(),ql[sl],diag,i%4096==0)))
                if len(pending)>=20:
                    collect()
        if i%2048==0:
            print("evaluated",i,flush=True)
    while pending:
        collect()
    pool.shutdown()
    for k,tensors in hist.items():
        x = arrays[k] = torch.cat(tensors).numpy()
        r = results[k] = dict(ap_p=(100*x[:,:2].mean(0,dtype=float)).tolist(),misses=int((x[:,1]==0).sum()))
        if s!="tuberlin":
            r.update(source=int((x[:,7]<11).sum()),win=float(x[:,5].mean(dtype=float)))
        print(s,k,r,flush=True)
    dest = OUT/f"read-{s}.npz"
    np.savez_compressed(dest,**arrays)
    meta.update(plan=PLAN,commit=commit,reference=study.sha(reference),lock=lock,keys=KEYS,sources=hashes,
                results=results,errors={"folded":peak.item(),"static":largest},npz_sha256=study.sha(dest))
    study.write(dest.with_suffix(".json"),meta)
    print(s,"ready",dest.stat().st_size,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="freeze":
        freeze(sys.argv[2])
    else:
        run(*sys.argv[1:])
