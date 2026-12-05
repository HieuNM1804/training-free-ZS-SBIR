"""Estimate a source-only nuisance metric and measure all query/gallery pairs unchanged."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from experiments.fixed_photo_reference import bank,breadth,extend,study
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import neighbour_variation as mechanism
from tf_sbir.fixed_photo_reference import FixedPhotos


def sources():
    return {**study.sources(),**{p.relative_to(bank.ROOT).as_posix():encode.sha(p) for p in
        (Path(__file__),Path(mechanism.__file__),Path(extend.__file__),Path(breadth.__file__))}}


def memory(size):
    prefix="" if size=="small" else size+"-"
    meta=evaluate.read(bank.DEST/(prefix+"anchors.json"))
    path=bank.DEST/(prefix+"anchors.pt")
    assert meta["rows_excluded"]==0 and encode.sha(path)==meta["bank_sha256"]
    m=torch.load(path,mmap=True,weights_only=True)
    assert len(m["ids"])==meta["rows"]
    return meta,m


def fits(size):
    meta,m=memory(size)
    stat=mechanism.estimate(m["native"].cuda(),m["patch"].cuda())
    path=bank.DEST/f"neighbours-{size}.pt"
    tmp=path.with_suffix(".partial")
    torch.save({"sources":sources(),"bank":meta["bank_sha256"],"stats":stat},tmp)
    tmp.replace(path)
    print(size,{k:v for k,v in stat.items() if not isinstance(v,torch.Tensor)},flush=True)


def select(size):
    files=[bank.DEST/f"neighbours-{size}-pilot-{s}.json" for s in bank.SPLITS[:2]]
    records=[evaluate.read(p) for p in files]
    assert all(r["sources"]==sources() for r in records)
    ns=[k+"/"+m for k in ("within","odds") for m in ("b1","words")]
    values={n:np.mean([r["scores"][n] for r in records],axis=0).tolist() for n in ns}
    selected=[max((n for n in ns if n.endswith("/"+m)),key=lambda n:tuple(values[n])) for m in ("b1","words")]
    encode.write_json(bank.DEST/f"neighbours-{size}-shortlist.json",{"sources":sources(),"scores":values,
        "candidates":["previous","public_word_factor",*selected],"inputs":[encode.sha(p) for p in files]})
    print(size,selected,flush=True)


@torch.inference_mode()
def run(size,split,phase):
    started=time.monotonic()
    meta,m=memory(size)
    path=bank.DEST/f"neighbours-{size}.pt"
    record=torch.load(path,weights_only=True)
    assert record["bank"]==meta["bank_sha256"] and record["sources"]==sources()
    model=mechanism.Geometry(FixedPhotos(bank.ROOT/"baselines/text601_k8_sum",m),record["stats"])
    if split=="tuberlin":
        lock=evaluate.read(bank.DEST/"decision.json")
        assert lock["neighbours_sources"]==sources() and phase=="full"
        names=lock["tu_neighbours"]
    elif phase=="full":
        lock=evaluate.read(bank.DEST/f"neighbours-{size}-shortlist.json")
        assert lock["sources"]==sources()
        names=lock["candidates"]
    else:
        names=None
    q,g,ql,gl,rows,classes,cov=evaluate.load_split(bank.OLD,split)
    idx=study.subset(rows["sketch"]) if phase=="pilot" else np.arange(len(ql))
    q={k:v[idx] for k,v in q.items()}
    ql=ql[idx]
    qf=study.factors(model,q,"sketch")
    gf=study.factors(model,g,"photo")
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    hist={}
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        sims=mechanism.scores(qf,gf,sl)
        batch_names=list(sims) if names is None else list(dict.fromkeys(["baseline1","previous","public_word_factor",
            "patch_only","white/b1","wrong/b1","white/words","wrong/words","words_only",*names,
            *[n.split("/")[0]+"/image" for n in names if "/" in n]]))
        for n in batch_names:
            x=sims[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==lock["primary"]):
                vals=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                vals=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i==0:
                    check=evaluate.evaluate_batch([(x[0],ql[0])],gl,mk,pk)
                    assert (check[0]-vals[0]).abs().max()<1e-6
            hist.setdefault(n,[]).append(vals)
        if i%4096==0:print(size,phase,split,i,flush=True)
    arr={k:torch.cat(v).numpy() for k,v in hist.items()}
    f=bank.DEST/f"neighbours-{size}-{phase}-{split}.npz"
    np.savez_compressed(f,**arr,query_index=idx,class_id=ql.numpy())
    scores={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arr.items()}
    encode.write_json(f.with_suffix(".json"),{"sources":sources(),"phase":phase,"split":split,"queries":len(ql),
        "photos":len(gl),"coverage":cov,"classes":classes,"scores":scores,"seed":42,"anchors":meta["rows"],
        "bank":meta["bank_sha256"],"metric_sha256":encode.sha(path),"npz_sha256":encode.sha(f),
        "hardware":torch.cuda.get_device_name(),"seconds":time.monotonic()-started})
    print(size,split,sorted([(round(v[0],3),n) for n,v in scores.items()],reverse=True)[:7],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--size",choices=("small","broad"),required=True)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--split",choices=bank.SPLITS)
    p.add_argument("--estimate",action="store_true")
    p.add_argument("--shortlist",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if a.estimate:fits(a.size)
    elif a.shortlist:select(a.size)
    else:run(a.size,a.split,a.phase)
