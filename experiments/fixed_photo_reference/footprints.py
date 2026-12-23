"""Compare identical nouns with visually grounded correspondences over an immutable seen reference."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from experiments.fixed_photo_reference import bank,study,extend,breadth
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import word_footprints as model
from tf_sbir.fixed_photo_reference import FixedPhotos


GROUPS={"names":["same_root","cross_root","same_corr","cross_corr"],
        "visual":["visual_read_b1","supported_photo","supported_both"],
        "fallback":["open_query","open_pair"]}


def sources():
    return {**study.sources(),**{p.relative_to(bank.ROOT).as_posix():encode.sha(p) for p in
            (Path(__file__),Path(model.__file__),Path(extend.__file__),Path(breadth.__file__))}}


def select(size):
    files=[bank.DEST/f"foot-{size}-pilot-{s}.json" for s in bank.SPLITS[:2]]
    d=[evaluate.read(p) for p in files];assert all(x["sources"]==sources() for x in d)
    allowed=["previous","public_word_factor"]+sum(GROUPS.values(),[])
    means={n:np.mean([x["scores"][n] for x in d],axis=0).tolist() for n in allowed}
    by={k:max(names,key=lambda n:tuple(means[n])) for k,names in GROUPS.items()}
    chosen=list(dict.fromkeys(["previous","public_word_factor",*by.values()]))
    encode.write_json(bank.DEST/f"foot-{size}-shortlist.json",{"sources":sources(),"candidates":chosen,
        "by_group":by,"scores":means,"inputs":[encode.sha(f) for f in files]})
    print(size,by,flush=True)


@torch.inference_mode()
def run(split,size,phase):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    started=time.monotonic()
    prefix="" if size=="small" else size+"-"
    mdfile=bank.DEST/(prefix+"anchors.json")
    for _ in range(900):
        if mdfile.exists():break
        time.sleep(1)
    md=evaluate.read(mdfile);file=bank.DEST/(prefix+"anchors.pt")
    assert md["rows_excluded"]==0 and encode.sha(file)==md["bank_sha256"]
    d=torch.load(file,mmap=True,weights_only=True);assert len(d["ids"])==md["rows"]
    m=model.Footprints(FixedPhotos(bank.ROOT/"baselines/text601_k8_sum",d))
    if split=="tuberlin":
        decision=evaluate.read(bank.DEST/"decision.json")
        assert phase=="full" and decision["footprint_sources"]==sources()
        sel=decision["tu_footprint"]
    elif phase=="full":
        approved=evaluate.read(bank.DEST/f"foot-{size}-shortlist.json");assert approved["sources"]==sources()
        sel=approved["candidates"]
    else:sel=None
    q,g,ql,gl,rows,classes,cov=evaluate.load_split(bank.OLD,split)
    idx=study.subset(rows["sketch"]) if phase=="pilot" else np.arange(len(ql))
    q={k:x[idx] for k,x in q.items()};ql=ql[idx]
    qf=study.factors(m,q,"sketch");gf=study.factors(m,g,"photo")
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    hist={}
    for i in range(0,len(ql),64):
        sl=slice(i,i+64);batch=model.scores(qf,gf,sl)
        names=list(batch) if sel is None else list(dict.fromkeys(["baseline1","previous","public_word_factor",*sel,
            "words_only","shuffled","cross_corr_alone","cross_corr_no_visual","cross_root_alone","cross_root_no_visual",
            "supported_only","supported_no_visual"]))
        for name in names:
            x=batch[name].cpu()
            if phase=="full" and (name=="baseline1" or split=="tuberlin" and name==decision["primary"]):
                val=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                val=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i==0:
                    ref=evaluate.evaluate_batch([(x[0],ql[i])],gl,mk,pk)
                    assert (ref[0]-val[0]).abs().max()<1e-6
            hist.setdefault(name,[]).append(val)
        if i%4096==0:print(size,phase,split,i,flush=True)
    arr={n:torch.cat(v).numpy() for n,v in hist.items()}
    out=bank.DEST/f"foot-{size}-{phase}-{split}.npz"
    np.savez_compressed(out,**arr,class_id=ql.numpy(),query_index=idx,query_agreement=qf["reliability"].cpu().numpy())
    scores={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arr.items()}
    encode.write_json(out.with_suffix(".json"),{"sources":sources(),"scores":scores,"phase":phase,"split":split,
        "size":size,"anchors":md["rows"],"bank":md["bank_sha256"],"queries":len(ql),"photos":len(gl),"classes":classes,
        "coverage":cov,"npz_sha256":encode.sha(out),"seconds":time.monotonic()-started,"hardware":torch.cuda.get_device_name()})
    print(size,split,sorted([(round(v[0],3),n) for n,v in scores.items()],reverse=True)[:8],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--size",choices=("small","larger","broad"),required=True)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot");p.add_argument("--split",choices=bank.SPLITS)
    p.add_argument("--shortlist",action="store_true");a=p.parse_args()
    if a.shortlist:select(a.size)
    else:run(a.split,a.size,a.phase)
