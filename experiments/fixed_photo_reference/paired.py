"""Pairing controls, fixed bank size control and full-split evaluation for seen-photo evidence."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from experiments.fixed_photo_reference import bank,extend,study
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import paired_photo_frames as paired
from tf_sbir.fixed_photo_reference import FixedPhotos


def sources():
    return {**study.sources(),**{p.relative_to(bank.ROOT).as_posix():encode.sha(p) for p in
            (Path(__file__),Path(paired.__file__),Path(extend.__file__))}}


def shortlist(size):
    files=[study.OUT/f"paired-{size}-pilot-{s}.json" for s in bank.SPLITS[:2]]
    data=[evaluate.read(f) for f in files]
    assert all(d["sources"]==sources() for d in data)
    scores={n:np.mean([d["scores"][n] for d in data],axis=0).tolist() for n in paired.candidates()}
    direct=[n for n in paired.candidates() if n not in ("previous","public_word_factor") and "word_factor" not in n and not n.startswith("ground_")]
    grounded=[n for n in paired.candidates() if n.startswith("ground_")]
    choose=lambda a:max(a,key=lambda n:tuple(scores[n]))
    names=list(dict.fromkeys(["previous","public_word_factor",choose(direct),choose(grounded),
                              choose(["gallery_word_factor","residual_word_factor"]),choose(paired.candidates())]))
    result={"size":size,"candidates":names,"scores":scores,"sources":sources(),"inputs":[encode.sha(f) for f in files]}
    encode.write_json(study.OUT/f"paired-{size}-shortlist.json",result);print(names,flush=True)


@torch.inference_mode()
def run(split,phase,size):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.monotonic()
    prefix="" if size=="small" else "larger-"
    meta_path=bank.DEST/(prefix+"anchors.json")
    for _ in range(900):
        if meta_path.exists():break
        time.sleep(1)
    meta=evaluate.read(meta_path);file=bank.DEST/(prefix+"anchors.pt")
    assert meta["bank_sha256"]==encode.sha(file)
    if split=="tuberlin":
        decision=evaluate.read(bank.DEST/"decision.json")
        assert decision["paired_sources"]==sources() and phase=="full"
        selected=decision["tu_paired"]
    elif phase=="full":
        select=evaluate.read(study.OUT/f"paired-{size}-shortlist.json")
        assert select["sources"]==sources()
        selected=select["candidates"]
    else:selected=None
    data=torch.load(file,mmap=True,weights_only=True);assert len(data["ids"])==meta["rows"] and meta["rows_excluded"]==0
    ref=FixedPhotos(bank.ROOT/"baselines/text601_k8_sum",data)
    m=paired.PairedPhotos(ref)
    q,g,ql,gl,rows,classes,coverage=evaluate.load_split(bank.OLD,split)
    idx=study.subset(rows["sketch"]) if phase=="pilot" else np.arange(len(ql))
    q={k:v[idx] for k,v in q.items()};ql=ql[idx]
    qf=study.factors(m,q,"sketch");gf=study.factors(m,g,"photo")
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    hist={}
    for lo in range(0,len(idx),64):
        sl=slice(lo,lo+64);scores=paired.score(qf,gf,sl)
        names=list(scores) if selected is None else list(dict.fromkeys(["baseline1","previous","public_word_factor",*selected,
              "ground_names_only","ground_without_image","ground_shuffled","global_displacement","incorrect_pair",
              "gallery_text_only","residual_only"]))
        for n in names:
            sims=scores[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==decision["primary"]):
                values=evaluate.evaluate_batch(list(zip(sims,ql[sl],strict=True)),gl,mk,pk)
            else:
                values=evaluate.batched_metrics(sims,ql[sl],gl,mk,pk)
                if lo==0:
                    canon=evaluate.evaluate_batch([(sims[0],ql[lo])],gl,mk,pk)
                    assert (values[0]-canon[0]).abs().max()<1e-6
            hist.setdefault(n,[]).append(values)
        if lo%4096==0:print(size,phase,split,lo,flush=True)
    arr={n:torch.cat(v).numpy() for n,v in hist.items()}
    path=study.OUT/f"paired-{size}-{phase}-{split}.npz"
    np.savez_compressed(path,**arr,class_id=ql.numpy(),query_index=idx)
    scores={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arr.items()}
    encode.write_json(path.with_suffix(".json"),{"sources":sources(),"scores":scores,"queries":len(ql),"photos":len(gl),
        "classes":classes,"coverage":coverage,"split":split,"phase":phase,"anchors":len(data["ids"]),
        "bank":meta["bank_sha256"],"npz_sha256":encode.sha(path),"seconds":time.monotonic()-start,
        "hardware":torch.cuda.get_device_name(),"seed":42})
    print(sorted([(round(v[0],3),n) for n,v in scores.items()],reverse=True)[:8],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--split",choices=bank.SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--size",choices=("small","larger"),required=True)
    p.add_argument("--shortlist",action="store_true")
    a=p.parse_args()
    if a.shortlist:shortlist(a.size)
    else:run(a.split,a.phase,a.size)
