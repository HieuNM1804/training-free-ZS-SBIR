"""Full-gallery development on Sketchy; TU requires the matching two-Sketchy lock."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.text_visual_fusion import encode, evaluate
import tf_sbir.latent_evidence as mechanism
from tf_sbir.metrics import evaluate_batch


ROOT = Path(__file__).resolve().parents[2]
CACHE = Path("/kaggle/working/text-query-visual-fusion/run")
OUT = ROOT/"results"
SPLITS = ("sketchy_1", "sketchy_2", "tuberlin")
READS = ("photo_clip_root","neuron_clip_root")
MODES = ("both","visual","text","affinity","text_product","visual_product","shuffle")
CANDIDATES = ("previous", "photo_clip_root/both", "photo_clip_root/text",
              "neuron_clip_root/both", "neuron_clip_root/visual")


def signature():
    return {str(p.relative_to(ROOT)):encode.sha(p) for p in
            (Path(__file__),Path(mechanism.__file__),Path(evaluate.__file__),
             ROOT/"tf_sbir/text_visual_fusion.py",ROOT/"tf_sbir/metrics.py")}


def select_queries(paths, n=32):
    groups = {}
    for i,p in enumerate(paths):
        groups.setdefault(p.split("/")[2],[]).append(i)
    chosen = [i for ids in groups.values() for i in sorted(ids,key=lambda i:
              hashlib.sha256(("latent-42/"+paths[i]).encode()).digest())[:n]]
    return np.sort(chosen)


def grid():
    return (["baseline1","patch","previous"]+[read+"/"+mode for read in READS for mode in MODES]
            +[read+"/both" for read in ("photo_30_root","b1_clip_root","photo_clip_linear","neuron_clip_linear")])


def metrics(values, targets, gallery, split, exact):
    mk,pk = (200,200) if split=="sketchy_2" else (0,100)
    if exact:
        return evaluate_batch(list(zip(values,targets,strict=True)),gallery,mk,pk)
    return evaluate.batched_metrics(values,targets,gallery,mk,pk)


def lock_study():
    full = [evaluate.read(OUT/f"full-{s}.json") for s in SPLITS[:2]]
    assert all(r["sources"]==signature() for r in full)
    scores = {n:np.mean([r["scores"][n] for r in full],axis=0).tolist() for n in CANDIDATES}
    primary = max(CANDIDATES,key=lambda n:tuple(scores[n]))
    lock = {"primary":primary,"ranking_on_two_sketchy":scores,"sources":signature(),
            "sha256_sketchy":[encode.sha(OUT/f"full-{s}.json") for s in SPLITS[:2]],
            "requirements":"mAP >= 75 percent on each split full gallery, one unchanged candidate",
            "locked_unix":time.time()}
    path=OUT/"lock.json"
    if path.exists():
        assert evaluate.read(path)["sources"]==lock["sources"] and evaluate.read(path)["primary"]==primary
    else:
        encode.write_json(path,lock)
    print(primary,scores[primary],flush=True)


@torch.inference_mode()
def run(split, phase):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    start = time.monotonic()
    if split=="tuberlin":
        assert phase=="full"
        lock = evaluate.read(OUT/"lock.json")
        assert lock["sources"]==signature()
        names=list(dict.fromkeys(["baseline1","patch","previous",*CANDIDATES,lock["primary"]]))
        for name in list(names):
            if "/" in name:
                branch=name.split("/")[0]
                names+= [branch+"/affinity",branch+"/text_product",branch+"/shuffle"]
        names=list(dict.fromkeys(names))
    elif phase=="pilot" or split=="seen":
        names=grid()
    else:
        names=list(dict.fromkeys(["baseline1","patch",*CANDIDATES]
              +[read+"/"+mode for read in READS for mode in ("affinity","text_product","shuffle")]))
    q,g,ql,gl,rows,categories,coverage=evaluate.load_split(CACHE,split)
    idx=np.arange(len(ql)) if phase=="full" or split=="seen" else select_queries(rows["sketch"])
    q={k:x[idx] for k,x in q.items()}
    ql=ql[idx]
    ck=next(Path("/kaggle/input").glob("*/*/clipvit32/ViT-B-32.pt"))
    bank=mechanism.Dictionaries(ROOT/"baselines/text601_k8_sum",ck)
    text,pq=mechanism.fixed_query(bank.text,q["native"])
    canonical_error=evaluate.reference_check(bank.text,q["native"],text)
    frames=sorted({name.split("/")[0] for name in names if "/" in name})
    packed={n:bank.frames(n,q,g,pq) for n in frames}
    hist={}
    top={}
    max_error=0.
    for name in names:
        values=[]
        first=[]
        for i in range(0,len(ql),64):
            sl=slice(i,i+64)
            b=text[sl]@g["native"].T
            v=q["patch"][sl]@g["patch"].T
            if name=="baseline1":
                scores=b
            elif name=="patch":
                scores=v
            elif name=="previous":
                scores=.75*b+.25*v
            else:
                frame,mode=name.split("/")
                a,z=packed[frame]
                # Fixed nonidentity relabeling, identical across sketches and splits.
                x=a[sl].roll(a.shape[1]//2,dims=1) if mode=="shuffle" else a[sl]
                scores=mechanism.score(b,v,x@z.T,mode)
            scores=scores.cpu()
            exact=(phase=="full" and (name=="baseline1" or split=="tuberlin" and name==lock["primary"]))
            m=metrics(scores,ql[sl],gl,split,exact)
            if not exact and (i==0 or i+64>=len(ql)):
                ref=metrics(scores[:1],ql[sl][:1],gl,split,True)
                max_error=max(max_error,(m[:1]-ref).abs().max().item())
                assert max_error<1e-6
            values.append(m)
            first.append(gl[scores.argmax(1)].eq(ql[sl]))
        hist[name]=torch.cat(values).numpy()
        top[name]=torch.cat(first).numpy()
        print(split,phase,name,np.round(100*hist[name].mean(axis=0,dtype=np.float64),3),flush=True)
    scores={n:(a.mean(axis=0,dtype=np.float64)*100).tolist() for n,a in hist.items()}
    prefix=f"{phase}-{split}"
    npz=OUT/f"{prefix}.npz"
    with npz.open("wb") as fp:
        np.savez_compressed(fp,**hist,**{"top1_"+n:v for n,v in top.items()},class_id=ql.numpy(),query_index=idx)
    encode.write_json(OUT/f"{prefix}.json",{"split":split,"phase":phase,"queries":len(idx),"photos":len(gl),
             "classes":categories,"scores":scores,"sources":signature(),"coverage":coverage,"seed":42,
             "query_indices_sha256":hashlib.sha256(idx.tobytes()).hexdigest(),"npz_sha256":encode.sha(npz),
             "query_reference_error":canonical_error,"metric_reference_error":max_error,
             "native_temperature":bank.scale,"hardware":torch.cuda.get_device_name(),"seconds":time.monotonic()-start})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=("seen",)+SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--lock",action="store_true")
    args=p.parse_args()
    if args.lock:
        lock_study()
    else:
        run(args.split,args.phase)
