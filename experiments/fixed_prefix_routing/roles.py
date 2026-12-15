"""How much of prompt transport remains visible in name probabilities and in retrieval?"""

import sys
from collections import defaultdict,deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import numpy as np

from experiments.fixed_prefix_routing import replay
from tf_sbir import fixed_prefix_routing as fact


data,study,old = replay.data,replay.study,replay.old
PLAN = ("With CLIP RGB endpoints frozen, compare the same vocabulary through both text prefixes. "
        "Each factor switches from reversed to prescribed roles for both images together. "
        "Use word dot product only as in the original native lexical ablation. Include "
        "one common prefix for both domains at each endpoint and the historical and prescribed "
        "template changes one side at a time. H1: value share of the centered logit-change "
        "energy exceeds 50 percent on each image domain. H2: assigning the prompts their "
        "prescribed roles improves mean AP and same-class source wins relative to reversal. "
        "H3: the signed AP contribution of values exceeds the sum of both key contributions "
        "on each split. Compare full factorial with individual swaps and interactions. "
        "No candidate choice, parameter selection, image augmentation or transfer.")
EXTRA = ("same_drawing","same_photo","bank","change_sketch","change_photo")
KEYS = tuple(f"swap{i}" for i in range(8))+EXTRA


@torch.inference_mode()
def encode(features,corners,archived):
    probs = []
    energy = []
    for x in features.split(384):
        z = 100*(x@corners.transpose(1,2))
        assert z.shape==(8,len(x),601)
        d = z.double()
        changes = fact.shapley(d)
        net = d[7]-d[0]
        torch.testing.assert_close(changes.sum(0),net,atol=1e-9,rtol=0)
        block = torch.cat((net[None],changes),0)
        centered = block-block.mean(2,keepdim=True)
        energy.append(torch.stack(((centered*centered[:1]).mean(2),
                      (block*block[:1]).mean(2)),2).transpose(0,1).cpu())
        probs.append(z.softmax(2))
    return torch.cat(probs,1),torch.cat(energy).numpy(),(100*(features@archived.T)).softmax(1)


@torch.inference_mode()
def run(split,commit):
    assert split in replay.SPLITS
    data.setup()
    canonical = replay.text()
    corners = torch.load(study.CACHE/"text.pt",map_location="cuda",weights_only=True)["corners"]
    assert (corners[[0,7]]-canonical).norm(dim=2).max()<1e-4
    # Use the exact canonical endpoints even though the factorized replay agrees within rounding.
    corners[[0,7]] = canonical
    bank = data.word_banks()
    iq,ig,ql,gl,paths,classes,coverage = data.evaluate.load_split(old.cache,split)
    q,qs,oldq = encode(iq["native"],corners,bank["source"])
    g,gs,oldg = encode(ig["native"],corners,bank["target"])
    src = old.study.original.pilot.origin.previous.original.match(paths,ql,gl).cuda()
    photos = gl.cuda()
    pairs = [(q[7-i],g[i]) for i in range(8)]+[(q[0],g[0]),(q[7],g[7]),(oldq,oldg),
                                             (q[0],oldg),(oldq,g[7])]
    pending = deque()
    pool = ThreadPoolExecutor(max_workers=2)
    hist,results = defaultdict(list),{}
    def collect():
        name,future = pending.popleft()
        hist[name].append(future.result())
    @torch.inference_mode()
    def measure(x,l,d,canonical):
        return torch.cat((data.metric(x,l,gl,split,canonical=canonical),d),1)
    for i in range(0,len(ql),64):
        sl = slice(i,i+64)
        l,a = ql[sl].cuda(),src[sl]
        true = l[:,None]==photos[None]
        for k,(p,y) in zip(KEYS,pairs,strict=True):
            score = p[sl]@y.T
            x = score.gather(1,a[:,None])[:,0]
            diag = old.study.original.pilot.origin.rows(score,a,l,photos)
            right = (score*true).sum(1)/true.sum(1)
            wrong = (score*~true).sum(1)/(~true).sum(1)
            same = ((score*true).sum(1)-x)/(true.sum(1)-1)
            extra = torch.stack((right,wrong,x-same,right-wrong),1)
            assert torch.isfinite(extra).all()
            fields = torch.cat((diag,extra),1).cpu()
            pending.append((k,pool.submit(measure,score.cpu(),ql[sl],fields,i%4096==0)))
            if len(pending)>=24:
                collect()
        if i%2048==0:
            print(split,i,flush=True)
    while pending:
        collect()
    pool.shutdown()
    arrays = dict(query_index=np.arange(len(ql)),class_id=ql.numpy(),photo_class=gl.numpy(),
                  source_id=src.cpu().numpy(),sketch_energy=qs,photo_energy=gs)
    for k in KEYS:
        z = arrays[k] = torch.cat(hist[k]).numpy()
        r = results[k] = dict(ap_p=(100*z[:,:2].mean(0,dtype=float)).tolist(),win=float(z[:,5].mean(dtype=float)),
                              source=int((z[:,7]<11).sum()),misses=int((z[:,1]==0).sum()))
        print(k,r,flush=True)
    f = study.OUT/f"role-{split}.npz"
    np.savez_compressed(f,**arrays)
    files = {**replay.sources(),Path(__file__).relative_to(study.ROOT).as_posix():study.sha(Path(__file__))}
    study.write(f.with_suffix(".json"),dict(commit=commit,branch=replay.BRANCH,text=study.sha(replay.TEXT),
        plan=PLAN,keys=KEYS,results=results,sources=files,seed=42,classes=classes,coverage=coverage,
        device=torch.cuda.get_device_name(),split=split,photos=len(gl),queries=len(ql),npz_sha256=study.sha(f)))
    print("ready",split,f.stat().st_size,flush=True)


if __name__=="__main__":
    run(*sys.argv[1:])
