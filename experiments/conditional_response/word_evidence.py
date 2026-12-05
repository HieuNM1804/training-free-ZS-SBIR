"""Test whether visual retrieval of seen anchors identifies missing or misweighted B1 words."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

from experiments.conditional_response import study
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import anchor_word_evidence as mechanism
from tf_sbir.text_visual_fusion import TextQuery


NAMES=("restricted","renewed","log_mass")


def sources():
    return {**study.sources(),**{p.relative_to(study.ROOT).as_posix():encode.sha(p) for p in (Path(__file__),Path(mechanism.__file__))}}


def select(k,beta):
    prefix=f"w{k}b{beta}-"
    files=[study.OUT/(prefix+"pilot-"+s+".json") for s in study.SPLITS[:2]]
    rec=[evaluate.read(f) for f in files]
    assert all(r["sources"]==sources() for r in rec)
    values={n:np.mean([r["scores"][n] for r in rec],axis=0).tolist() for n in NAMES}
    best=max(NAMES,key=lambda n:tuple(values[n]))
    encode.write_json(study.OUT/(prefix+"shortlist.json"),{"sources":sources(),"candidates":["unchanged",best],
        "scores":values,"inputs":[encode.sha(f) for f in files]})
    print(k,beta,best,values,flush=True)


@torch.inference_mode()
def run(k,beta,split,phase):
    start=time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    pref=f"w{k}b{beta}-"
    if split=="tuberlin":
        lock=evaluate.read(study.OUT/"decision.json")
        assert phase=="full" and lock["word_sources"]==sources() and lock["k"]==k and lock["beta"]==beta
        selected=lock["tu_words"]
    elif phase=="full":
        lock=evaluate.read(study.OUT/(pref+"shortlist.json"))
        assert lock["sources"]==sources()
        selected=lock["candidates"]
    else:
        selected=None
    info=evaluate.read(study.REFS/"anchors.json")
    path=study.REFS/"anchors.pt"
    assert info["rows_excluded"]==0 and info["rows"]==info["original"]==4096 and encode.sha(path)==info["bank_sha256"]
    refs=torch.load(path,mmap=True,weights_only=True)
    assert len(refs["ids"])==4096
    model=TextQuery(study.ROOT/"baselines/text601_k8_sum/constants.pt")
    m=mechanism.WordEvidence(model,refs["native"].cuda(),refs["patch"].cuda())
    q,g,ql,gl,rows,classes,cov=evaluate.load_split(study.CACHE,split)
    groups={}
    for i,p in enumerate(rows["sketch"]):groups.setdefault(p.split("/")[2],[]).append(i)
    if phase=="pilot":
        idx=np.sort([i for ids in groups.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
            ("latent-42/"+rows["sketch"][j]).encode()).digest())[:32]])
    else:
        idx=np.arange(len(ql))
    q={n:v[idx] for n,v in q.items()}
    ql=ql[idx]
    result={}
    for i in range(0,len(ql),128):
        portion=m.read({n:v[i:i+128] for n,v in q.items()},k,beta)
        for n,v in portion.items():result.setdefault(n,[]).append(v)
    data={n:torch.cat(v) for n,v in result.items()}
    historical=study.query()(model,q["native"],k,beta)
    replay=float((historical-data["original"]).abs().max())
    assert replay<2e-6
    visual=m.visual(g["patch"])
    hist={}
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    for i in range(0,len(ql),64):
        sl=slice(i,i+64)
        b=historical[sl]@g["native"].T
        v=data["visual"][sl]@visual.T
        orig=.75*b+.25*v
        sims={"baseline1":b,"white_only":v,"unchanged":orig}
        for n in (*NAMES,"wrong","image_word"):
            t=data[n][sl]@g["native"].T
            sims[n]=.75*t+.25*v
            sims[n+"/text_only"]=t
        ns=list(sims) if selected is None else list(dict.fromkeys(["baseline1","white_only","unchanged",
            "wrong","image_word","restricted","renewed","log_mass",*selected,
            *[n+"/text_only" for n in selected if n!="unchanged"]]))
        for n in ns:
            x=sims[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==lock["primary"]):
                val=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                val=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i==0:
                    chk=evaluate.evaluate_batch([(x[0],ql[0])],gl,mk,pk)
                    assert (chk[0]-val[0]).abs().max()<1e-6
            hist.setdefault(n,[]).append(val)
        if i%4096==0:print(k,beta,phase,split,i,flush=True)
    arr={n:torch.cat(v).numpy() for n,v in hist.items()}
    changed=data["changed"].cpu().numpy()
    f=study.OUT/(pref+phase+"-"+split+".npz")
    np.savez_compressed(f,**arr,query_index=idx,class_id=ql.numpy(),changed_noun=changed)
    scores={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arr.items()}
    switches={}
    for flag in (True,False):
        mask=changed==flag
        if mask.any():
            delta=(arr["renewed"][mask,0].astype(float)-arr["unchanged"][mask,0])*100
            switches[str(flag)]={"queries":int(mask.sum()),"mean_delta_pp":float(delta.mean()),
                "ap_improved":int((delta>0).sum()),"ap_worsened":int((delta<0).sum())}
    encode.write_json(f.with_suffix(".json"),{"sources":sources(),"phase":phase,"split":split,"k":k,"beta":beta,
        "queries":len(ql),"photos":len(gl),"classes":classes,"coverage":cov,"scores":scores,"seed":42,
        "anchors":4096,"bank":info["bank_sha256"],"b1_replay_error":replay,"uniform_null_error":m.null_error,
        "top_noun_changes":switches,"npz_sha256":encode.sha(f),"hardware":torch.cuda.get_device_name(),
        "seconds":time.monotonic()-start})
    print(split,sorted([(round(v[0],3),n) for n,v in scores.items()],reverse=True)[:7],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--k",type=int,default=8)
    p.add_argument("--beta",type=int,default=30)
    p.add_argument("--split",choices=study.SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--shortlist",action="store_true")
    a=p.parse_args()
    if a.shortlist:select(a.k,a.beta)
    else:run(a.k,a.beta,a.split,a.phase)
