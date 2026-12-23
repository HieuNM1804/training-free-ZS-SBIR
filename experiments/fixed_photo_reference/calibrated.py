"""Frozen, reference-only calibration of the original B1 and visual cosine."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from experiments.fixed_photo_reference import bank,study,extend,breadth
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import reference_likelihood as method
from tf_sbir.fixed_photo_reference import FixedPhotos


GROUPS={"null":["joint_null","joint_null_sqrt","joint_signed_sqrt","lexical_null","lexical_null_sqrt","open_set"],
        "visual":["matched","matched_diagonal","matched_symmetric"],
        "named":["matched_words","matched_symmetric_words","equal_words","ground_matched","ground_photo","ground_both"]}
ELIGIBLE=["previous","public_word_factor"]+sum(GROUPS.values(),[])


def sources():
    return {**study.sources(),**{p.relative_to(bank.ROOT).as_posix():encode.sha(p) for p in
            (Path(__file__),Path(method.__file__),Path(extend.__file__),Path(breadth.__file__))}}


def shortlist(size):
    files=[bank.DEST/f"calibrated-{size}-pilot-{s}.json" for s in bank.SPLITS[:2]]
    d=[evaluate.read(f) for f in files];assert all(r["sources"]==sources() for r in d)
    scores={n:np.mean([r["scores"][n] for r in d],axis=0).tolist() for n in ELIGIBLE}
    by_group={k:max(ns,key=lambda n:tuple(scores[n])) for k,ns in GROUPS.items()}
    names=list(dict.fromkeys(["previous","public_word_factor",*by_group.values()]))
    encode.write_json(bank.DEST/f"calibrated-{size}-shortlist.json",{"candidates":names,"sources":sources(),
        "by_group":by_group,"scores":scores,"inputs":[encode.sha(f) for f in files]})
    print(size,by_group,flush=True)


@torch.inference_mode()
def run(split,phase,size):
    torch.manual_seed(42);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.monotonic()
    prefix="" if size=="small" else size+"-"
    info=bank.DEST/(prefix+"anchors.json")
    for _ in range(900):
        if info.is_file():break
        time.sleep(1)
    md=evaluate.read(info);path=bank.DEST/(prefix+"anchors.pt");assert md["bank_sha256"]==encode.sha(path)
    memory=torch.load(path,weights_only=True,mmap=True)
    assert md["rows"]==len(memory["ids"]) and md["rows_excluded"]==0
    m=method.ReferenceLikelihood(FixedPhotos(bank.ROOT/"baselines/text601_k8_sum",memory))
    if split=="tuberlin":
        decision=evaluate.read(bank.DEST/"decision.json")
        assert decision["calibrated_sources"]==sources() and phase=="full"
        selected=decision["tu_calibrated"]
    elif phase=="full":
        selection=evaluate.read(bank.DEST/f"calibrated-{size}-shortlist.json")
        assert selection["sources"]==sources()
        selected=selection["candidates"]
    else:selected=None
    q,g,labels,gl,rows,classes,coverage=evaluate.load_split(bank.OLD,split)
    idx=study.subset(rows["sketch"]) if phase=="pilot" else np.arange(len(labels))
    q={k:x[idx] for k,x in q.items()};labels=labels[idx]
    qf=study.factors(m,q,"sketch");gf=study.factors(m,g,"photo")
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    hist={}
    for lo in range(0,len(idx),64):
        sl=slice(lo,lo+64)
        result=method.scores(qf,gf,sl)
        ns=list(result) if selected is None else list(dict.fromkeys(["baseline1","previous","public_word_factor",
            *selected,"words","no_visual_words","no_text_words","likelihood_uncalibrated","no_visual_null",
            "ground_only","ground_no_visual","wrong_ground"]))
        for n in ns:
            x=result[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==decision["primary"]):
                val=evaluate.evaluate_batch(list(zip(x,labels[sl],strict=True)),gl,mk,pk)
            else:
                val=evaluate.batched_metrics(x,labels[sl],gl,mk,pk)
                if lo==0:
                    ref=evaluate.evaluate_batch([(x[0],labels[lo])],gl,mk,pk)
                    assert (val[0]-ref[0]).abs().max()<1e-6
            hist.setdefault(n,[]).append(val)
        if lo%4096==0:print(size,phase,split,lo,flush=True)
    arr={n:torch.cat(v).numpy() for n,v in hist.items()}
    out=bank.DEST/f"calibrated-{size}-{phase}-{split}.npz"
    np.savez_compressed(out,**arr,class_id=labels.numpy(),query_index=idx,visual_weight=qf["weight"].cpu().numpy())
    scores={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arr.items()}
    encode.write_json(out.with_suffix(".json"),{"split":split,"phase":phase,"sources":sources(),"size":size,
        "bank":md["bank_sha256"],"anchors":md["rows"],"queries":len(labels),"photos":len(gl),"scores":scores,
        "coverage":coverage,"classes":classes,"npz_sha256":encode.sha(out),"seconds":time.monotonic()-start,
        "hardware":torch.cuda.get_device_name(),"seed":42})
    print(size,split,sorted([(round(s[0],3),n) for n,s in scores.items()],reverse=True)[:7],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--size",choices=("small","larger","broad"),required=True)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot");p.add_argument("--split",choices=bank.SPLITS)
    p.add_argument("--shortlist",action="store_true");a=p.parse_args()
    if a.shortlist:shortlist(a.size)
    else:run(a.split,a.phase,a.size)
