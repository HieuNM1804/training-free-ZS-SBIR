"""Exact AP deficits on Sketchy Ext-1. Labels and linkage only enter after cosine scoring."""
from pathlib import Path
import sys

import torch
import numpy as np
from experiments.ext1_visual_error_audit import capture as io, inversions
from experiments.text_visual_fusion import evaluate
from tf_sbir import metrics


PLAN = ("Partition every negative-before-positive inversion with its exact AP weight. "
        "Replay the same pair with the source photo and every other sketch drawn from it. "
        "Report all four combinations, rank the three largest, keep singleton loss separate. "
        "Hold images and gallery fixed. No alternative retrieval method or score adjustment.")
GROUPS = ("photo_wrong_redraw_wrong","photo_correct_redraw_wrong",
          "photo_correct_redraw_correct","photo_wrong_redraw_correct","no_redraw")


def order(x):
    z = ((x.cpu()+1)*.5).clamp(min=torch.finfo(torch.float32).eps,max=1.)
    idx = z.topk(z.shape[1],dim=1).indices
    return torch.empty_like(idx).scatter_(1,idx,torch.arange(1,idx.shape[1]+1).expand_as(idx)).short()


def split_loss(counts,peer_count):
    bad,photo,peer,both = counts.double().unbind(-1)
    n = peer_count[:,None,None]
    known = n>0
    b,r = both/n.clamp_min(1),peer/n.clamp_min(1)
    return torch.stack([b,r-b,(bad-photo)*known-r+b,photo*known-b,bad*~known],3)


@torch.inference_mode()
def run(mode,commit):
    io.setup()
    inversions.validate()
    q,g = io.features(mode)
    scores = torch.cat([(z@g.T).cpu() for z in q.split(64)])
    names,gl,src = io.labels()
    ql = gl[src]
    n,m = scores.shape
    c,p = len(names),int(gl.bincount().max())
    assert n==14179 and m==17100 and c==25 and p==800
    keys,sources = src.unique(return_inverse=True)
    peers = [torch.where(src==j)[0].tolist() for j in keys.tolist()]
    rows = [[len(peers[j])-1]+[v for v in peers[j] if v!=i] for i,j in enumerate(sources.tolist())]
    table = torch.nn.utils.rnn.pad_sequence([torch.tensor(v) for v in rows],batch_first=True).int().cuda()
    pp = torch.cat([(z@g.T).cpu() for z in g[keys].split(64)])
    values = []
    for i,z in enumerate(scores.split(64)):
        ids = ql[i*64:i*64+len(z)]
        v = evaluate.batched_metrics(z,ids,gl,0,100)
        if i%40==0:
            ref = metrics.evaluate_batch(list(zip(z,ids,strict=True)),gl,0,100)
            torch.testing.assert_close(v,ref,atol=1e-6,rtol=0)
        values.append(v)
    ap = torch.cat(values)
    print(mode,"official",ap.double().mean(0).tolist(),"peers",table.shape,flush=True)
    # Pad only the diagnostic counting table. No padding enters the ranking or the evaluator.
    perm = torch.full((c,p),m,dtype=torch.long)
    for j,size in enumerate(gl.bincount().tolist()):
        perm[j,:size] = torch.where(gl==j)[0]
    flat = perm.flatten()
    at = torch.empty(m,dtype=torch.long)
    at[flat[flat<m]] = torch.where(flat<m)[0]
    assert torch.equal(flat[at],torch.arange(m))
    original = torch.cat([order(z) for z in torch.cat([scores,pp]).split(128)])
    ranks = torch.nn.functional.pad(original,(0,1),value=32767)[:,flat].contiguous().cuda()
    source_col = at[src].cuda()
    size = gl.bincount()[ql].cuda()
    sources,cls = sources.int().cuda(),ql.int().cuda()
    grouped,self_item,far = [],[],[]
    for i in range(0,n,64):
        k = min(64,n-i)
        sl = slice(i,i+k)
        counts = inversions.counts(ranks,sources,cls,table,i,k,p,c)
        pos = cls[sl,None].long()*p+torch.arange(p,device="cuda")
        rank = ranks[sl].gather(1,pos).double()
        # (rank_i - i) false positives precede the i-th hit. Each costs 1 / (P * rank_i).
        valid = rank<32767
        wrong = (rank-rank.argsort(1).argsort(1)-1)*valid
        counts *= valid[:,:,None,None]
        assert torch.equal(counts[:,:,:,0].sum(2),wrong.long())
        terms = split_loss(counts,table[sl,0])/((size[sl,None]*rank)[:,:,None,None])
        assert terms.min()>-1e-11
        grouped.append(terms.sum(1).cpu())
        item = terms.sum(2)
        self_item.append(item[pos==source_col[sl,None]].cpu())
        far.append((item*(rank>100)[:,:,None]).sum(1).cpu())
        if i%2048==0:
            print(mode,i,flush=True)
    loss = torch.cat(grouped)
    err = float((loss.sum((1,2))+ap[:,0]-1).abs().max())
    assert err<1e-6
    print("loss",100*loss.sum(1).mean(0),err,flush=True)
    dest = io.OUT/(mode+".npz")
    np.savez_compressed(dest,ap_p=ap.numpy(),loss=loss.numpy(),source_item=torch.cat(self_item).numpy(),
        after100=torch.cat(far).numpy(),
        query_index=np.arange(n),class_id=ql.numpy(),source_id=src.numpy(),photo_class=gl.numpy(),
        peer_count=table[:,0].cpu().numpy())
    files = [Path(__file__),Path(inversions.__file__),Path(io.__file__),Path(io.fixed.__file__),
             Path(io.visual.__file__),Path(evaluate.__file__),Path(metrics.__file__),
             io.ROOT/"baselines/text601_k8_sum/native_clip.py",io.ROOT/"tf_sbir/data.py",
             io.ROOT/"experiments/text_visual_fusion/encode.py"]
    tensors = {t:io.sha(io.META/(t+".pt")) for t in io.COVERAGE} if mode=="zero" else io.ARCHIVE
    meta = dict(split="sketchy_1",commit=commit,mode=mode,seen=0 if mode=="zero" else 4096,
                seed=42,plan=PLAN,checkpoint=io.visual.CHECKPOINT_SHA,groups=GROUPS,queries=n,photos=m,
                coverage=io.COVERAGE,classes=names,ap_p=ap.double().mean(0).tolist(),error=err,tensors=tensors,
                device=torch.cuda.get_device_name(),sources={f.relative_to(io.ROOT).as_posix():io.sha(f) for f in files},
                sha256=io.sha(dest))
    io.json.dump(meta,dest.with_suffix(".json").open("w"),indent=2)
    print("ready",mode,dest.stat().st_size,flush=True)


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2])
