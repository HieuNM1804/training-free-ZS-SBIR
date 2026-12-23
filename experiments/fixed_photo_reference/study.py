"""Select complete one-bank methods on Sketchy; hold TU until the decision is locked."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from experiments.fixed_photo_reference import bank
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import fixed_photo_reference as model


OUT=bank.DEST
GROUPS={
 "visual":["relative_images_b1","centered_image_b1","residual_image_b1","relative_root_images_b1"],
 "joint":["relative_joint","relative_uncentered","relative_root","relative_text_and_visual","reference_loglikelihood"],
 "paired":["paired_caption_with_image","word_reference_with_image","relative_and_public_words"],
 "prior":["prior_joint","conditional_joint","conditional_both"]}


def sources():
    return {p.relative_to(bank.ROOT).as_posix():encode.sha(p) for p in (Path(__file__),Path(bank.__file__),
        Path(model.__file__),Path(evaluate.__file__),bank.ROOT/"tf_sbir/text_visual_fusion.py",bank.ROOT/"tf_sbir/metrics.py")}


def subset(rows):
    groups={}
    for i,p in enumerate(rows):groups.setdefault(p.split("/")[2],[]).append(i)
    return np.sort([i for ids in groups.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
           ("latent-42/"+rows[j]).encode()).digest())[:32]])


def shortlist():
    pilots=[evaluate.read(OUT/f"pilot-{s}.json") for s in bank.SPLITS[:2]]
    assert all(r["sources"]==sources() for r in pilots)
    families={k:max(names,key=lambda n:tuple(np.mean([r["scores"][n] for r in pilots],axis=0))) for k,names in GROUPS.items()}
    best=list(dict.fromkeys(["previous","public_word_factor",*families.values()]))
    result={"candidates":best,"by_family":families,"sources":sources(),
        "bank_sha256":evaluate.read(OUT/"anchors.json")["bank_sha256"],
        "inputs":[encode.sha(OUT/f"pilot-{s}.json") for s in bank.SPLITS[:2]]}
    encode.write_json(OUT/"shortlist.json",result)
    print(families,flush=True)


def factors(m,data,role):
    values={}
    for lo in range(0,len(data["native"]),384):
        part=m.read({k:x[lo:lo+384] for k,x in data.items()},role)
        for k,x in part.items():values.setdefault(k,[]).append(x.cpu())
    return {k:torch.cat(x).cuda() for k,x in values.items()}


@torch.inference_mode()
def run(split,phase,thin=False):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.monotonic()
    audit=evaluate.read(OUT/"anchors.json")
    assert audit["bank_sha256"]==encode.sha(OUT/"anchors.pt")
    pack=torch.load(OUT/"anchors.pt",weights_only=True,mmap=True)
    assert len(pack["ids"])==audit["rows"]==audit["original"] and audit["rows_excluded"]==0
    if thin:pack={k:(v[::4] if k!="ids" else v[::4]) for k,v in pack.items()}
    ref=model.FixedPhotos(bank.ROOT/"baselines/text601_k8_sum",pack)
    if split=="tuberlin":
        dec=evaluate.read(OUT/"decision.json")
        assert dec["reference_sources"]==sources() and phase=="full"
        selected=dec["tu_reference"]
    elif phase=="full" or thin:
        s=evaluate.read(OUT/"shortlist.json")
        assert s["sources"]==sources() and s["bank_sha256"]==audit["bank_sha256"]
        selected=s["candidates"]
    else:selected=None
    q,g,ql,gl,rows,classes,coverage=evaluate.load_split(bank.OLD,split)
    idx=subset(rows["sketch"]) if phase=="pilot" else np.arange(len(ql))
    q={k:v[idx] for k,v in q.items()};ql=ql[idx]
    qf=factors(ref,q,"sketch");gf=factors(ref,g,"photo")
    m,p=(200,200) if split=="sketchy_2" else (0,100)
    hist={}
    max_error=0.
    for lo in range(0,len(idx),64):
        sl=slice(lo,lo+64)
        scores=model.score_batch(qf,gf,sl)
        names=list(scores) if selected is None else list(dict.fromkeys(
            ["baseline1","previous","public_word_factor","patch_only",*selected,
             "relative_images","relative_text","wrong_reference","prior_words_alone","prior_without_image","prior_shuffled"]))
        for n in names:
            sims=scores[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==dec["primary"]):
                values=evaluate.evaluate_batch(list(zip(sims,ql[sl],strict=True)),gl,m,p)
            else:values=evaluate.batched_metrics(sims,ql[sl],gl,m,p)
            if lo==0:
                canon=evaluate.evaluate_batch([(sims[0],ql[lo])],gl,m,p)
                max_error=max(max_error,(values[0]-canon[0]).abs().max().item())
                assert max_error<1e-6
            hist.setdefault(n,[]).append(values)
        if lo%2048==0: print(split,phase,lo,flush=True)
    arrays={n:torch.cat(parts).numpy() for n,parts in hist.items()}
    prefix="thin-" if thin else ""
    file=OUT/f"{prefix}{phase}-{split}.npz"
    np.savez_compressed(file,**arrays,class_id=ql.numpy(),query_index=idx)
    scores={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arrays.items()}
    encode.write_json(file.with_suffix(".json"),{"split":split,"phase":phase,"sources":sources(),"bank":audit["bank_sha256"],
        "anchors":len(pack["ids"]),"queries":len(idx),"photos":len(gl),"classes":classes,"coverage":coverage,
        "scores":scores,"seed":42,"npz_sha256":encode.sha(file),"max_metric_error":max_error,
        "seconds":time.monotonic()-start,"hardware":torch.cuda.get_device_name()})
    print(sorted([(round(v[0],3),k) for k,v in scores.items()],reverse=True)[:8],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=bank.SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--thin",action="store_true")
    p.add_argument("--shortlist",action="store_true")
    a=p.parse_args()
    if a.shortlist:shortlist()
    else:run(a.split,a.phase,a.thin)
