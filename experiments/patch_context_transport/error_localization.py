"""Post-retrieval label intervention to locate loss in the fixed 601-word agreement score."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.patch_context_transport import capture,study
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.text_visual_fusion import TextQuery,check_file


def peer_views(p,labels,paths):
    # Diagnostic only: retain every original row. The leave-one-out mean excludes
    # exactly its own row, including when another row has identical pixels.
    lab=labels.to(p.device)
    count=torch.bincount(lab)
    assert count.min()>1
    total=torch.zeros((len(count),p.shape[1]),device=p.device,dtype=torch.float64)
    total.index_add_(0,lab,p.double())
    loo=((total[lab]-p.double())/(count[lab,None]-1)).to(p)
    peer=np.empty(len(labels),np.int64)
    for c in range(len(count)):
        ids=np.flatnonzero(labels.numpy()==c)
        ordered=sorted(ids,key=lambda i:hashlib.sha256(("peer-42/"+paths[i]).encode()).digest())
        peer[ordered]=np.roll(ordered,1)
    assert len(np.unique(peer))==len(peer) and (peer!=np.arange(len(peer))).all()
    return loo,p[peer]


def photo_metric(x):
    mu=x.double().mean(0)
    z=x.double()-mu
    e,u=torch.linalg.eigh((z.T@z/len(x)).cpu())
    scale=(e.clamp_min(0)+e.mean()).sqrt()
    return mu.to(x),((u/scale)@u.T).to(x),((u*scale)@u.T).to(x)


def ci(a,b,cls):
    _,group=np.unique(cls,return_inverse=True)
    count=np.bincount(group)
    gain=np.bincount(group,weights=100*(a.astype(float)-b))
    ids=np.random.default_rng(42).integers(len(count),size=(5000,len(count)))
    return np.quantile(gain[ids].sum(1)/count[ids].sum(1),[.025,.975]).tolist()


@torch.inference_mode()
def run(split):
    assert split in study.SPLITS[:2]
    started=time.monotonic()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    meta=evaluate.read(capture.REF/"anchors.json")
    f=capture.REF/"anchors.pt"
    assert meta["rows"]==meta["original"]==4096 and meta["rows_excluded"]==0 and encode.sha(f)==meta["bank_sha256"]
    memory=torch.load(f,mmap=True,weights_only=True)
    assert len(memory["ids"])==meta["rows"]
    q,g,ql,gl,paths,classes,cov=evaluate.load_split(capture.CACHE,split)
    model=TextQuery(study.ROOT/"baselines/text601_k8_sum/constants.pt")
    file=study.ROOT/"baselines/text601_k8_sum/raw-text-bank.pt"
    check_file(file,"c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e")
    bank=torch.load(file,map_location="cuda",weights_only=True)
    t=torch.cat([study.describe(model,study.text_prior(model,x),601,10) for x in q["native"].split(128)])
    qp=(100*(q["native"]@F.normalize(bank["source"].float(),dim=1).T)).softmax(1)
    gp=(100*(g["native"]@F.normalize(bank["target"].float(),dim=1).T)).softmax(1)
    qmean,qpeer=peer_views(qp,ql,paths["sketch"])
    gmean,gpeer=peer_views(gp,gl,paths["photo"])
    mu,pwhite,_=photo_metric(memory["patch"].cuda())
    _,white,dual=photo_metric(memory["native"].cuda())
    qw=F.normalize((q["patch"]-mu)@pwhite,dim=1)
    gw=F.normalize((g["patch"]-mu)@pwhite,dim=1)
    qt=F.normalize(t@dual,dim=1)
    gt=F.normalize(g["native"]@white,dim=1)
    hist=defaultdict(list)
    attribution=defaultdict(list)
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        word=qp[sl]@gp.T
        base=.75*(qt[sl]@gt.T)+.25*(qw[sl]@gw.T)
        actual=word*base
        sims={"actual":actual,"geometry_only":base,"word_only":word,
            "query_class_loo":(qmean[sl]@gp.T)*base,"photo_class_loo":(qp[sl]@gmean.T)*base,
            "both_class_loo":(qmean[sl]@gmean.T)*base,"query_peer":(qpeer[sl]@gp.T)*base,
            "photo_peer":(qp[sl]@gpeer.T)*base}
        rel=ql[sl,None].cuda()==gl[None,:].cuda()
        pos=actual.masked_fill(~rel,-torch.inf).argmax(1)
        neg=actual.masked_fill(rel,-torch.inf).argmax(1)
        row=torch.arange(len(pos),device="cuda")
        for key,mat in (("agreement",word),("geometry",base),("actual",actual)):
            attribution[key].append((mat[row,pos]-mat[row,neg]).cpu().numpy())
        for name,s in sims.items():
            x=s.cpu()
            if name=="actual":
                m=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                m=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i%2048==0:
                    check=evaluate.evaluate_batch([(x[0],ql[i])],gl,mk,pk)
                    assert (check[0]-m[0]).abs().max()<1e-6
            hist[name].append(m)
        if i%4096==0:print(split,i,flush=True)
    arrays={n:torch.cat(v).numpy() for n,v in hist.items()}
    source={**study.sources(),"experiments/patch_context_transport/error_localization.py":encode.sha(Path(__file__))}
    at={n:np.concatenate(v) for n,v in attribution.items()}
    wrong=at["actual"]<0
    categories={str((a,b)):int(np.sum(wrong & ((at["agreement"]>0)==a) & ((at["geometry"]>0)==b)))
                for a in (False,True) for b in (False,True)}
    scores={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arrays.items()}
    intervals={n:ci(v[:,0],arrays["actual"][:,0],ql.numpy()) for n,v in arrays.items() if n!="actual"}
    file=study.OUT/f"error-localization-{split}.npz"
    np.savez_compressed(file,**arrays,**{"margin_"+k:v for k,v in at.items()},class_id=ql.numpy(),query_index=np.arange(len(ql)))
    by_class={c:{n:float(100*v[ql.numpy()==j,0].mean(dtype=np.float64)) for n,v in arrays.items()} for j,c in enumerate(classes)}
    encode.write_json(file.with_suffix(".json"),{"diagnostic_only":True,"split":split,"queries":len(ql),
        "photos":len(gl),"coverage":cov,"scores":scores,"paired_map_gain_vs_actual_95ci":intervals,"class_map":by_class,
        "strict_top1_errors":int(wrong.sum()),"ties":int((at["actual"]==0).sum()),
        "error_pair_word_correct_geometry_correct":categories,"bank":meta["bank_sha256"],"seed":42,
        "sources":source,"npz_sha256":encode.sha(file),"seconds":time.monotonic()-started,
        "hardware":torch.cuda.get_device_name()})
    print(split,scores,categories,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--split",required=True,choices=study.SPLITS[:2]);run(p.parse_args().split)
