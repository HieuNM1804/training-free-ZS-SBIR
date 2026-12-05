"""All gallery entries and all 49 patch positions participate in every comparison."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import direct_patch_match as match
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA, TextQuery, check_file


ROOT=Path(__file__).resolve().parents[2]
CACHE=Path("/kaggle/working/text-query-visual-fusion/run")
REGION_DIR=Path("/kaggle/working/latent-evidence-sbir/regions")
REGION_SHA="ecb933d72e8925d14ce6ea89065a2f2acea6f6b0199dfedf5c765e80d7f047fa"
OUT=ROOT/"results"
SPLITS=("sketchy_1","sketchy_2","tuberlin")


def sources():
    return {p:encode.sha(ROOT/p) for p in ("experiments/direct_patch_correspondence/study.py",
        "tf_sbir/direct_patch_match.py","tf_sbir/text_visual_fusion.py","tf_sbir/metrics.py",
        "experiments/text_visual_fusion/evaluate.py","experiments/text_visual_fusion/encode.py")}


def read_patches(paths, through):
    positions=defaultdict(list)
    for i,path in enumerate(paths):
        positions[path].append(i)
    z=torch.empty((len(paths),49,512),dtype=torch.float16,device="cuda")
    mass=torch.empty((len(paths),49),device="cuda")
    filled=set()
    for n in range(through):
        manifest=evaluate.read(CACHE/f"chunk-{n:04}.json")
        pairs=[(i,d) for i,p in enumerate(manifest) for d in positions.get(p,())]
        if not pairs:
            continue
        data=torch.load(REGION_DIR/f"{n:04}.pt",weights_only=True,mmap=True)
        assert tuple(data["signature"])==(encode.rows_digest(manifest),CHECKPOINT_SHA,REGION_SHA)
        src,dst=map(list,zip(*pairs))
        assert filled.isdisjoint(dst)
        filled.update(dst)
        z[dst]=data["vectors"][src].cuda()
        mass[dst]=data["mass"][src].cuda()
    assert len(filled)==len(paths)
    pieces=[match.prepare(z[i:i+192],mass[i:i+192]) for i in range(0,len(paths),192)]
    return tuple(torch.cat(col) for col in zip(*pieces))


def select():
    pilot=[evaluate.read(OUT/f"pilot-{s}.json") for s in SPLITS[:2]]
    assert all(p["sources"]==sources() for p in pilot)
    base=["previous","public_word_factor"]
    candidates=[n+"/"+suffix for n in ("quadratic","gaussian") for suffix in ("b1","words")]
    values={n:np.mean([p["scores"][n] for p in pilot],axis=0).tolist() for n in base+candidates}
    chosen=[max((n for n in candidates if n.endswith("/"+k)),key=lambda n:tuple(values[n])) for k in ("b1","words")]
    encode.write_json(OUT/"shortlist.json",{"sources":sources(),"candidates":base+chosen,"scores":values,
        "inputs":[encode.sha(OUT/f"pilot-{s}.json") for s in SPLITS[:2]]})
    print(chosen,flush=True)


@torch.inference_mode()
def run(split,phase):
    started=time.monotonic()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True)
    if split=="tuberlin":
        lock=evaluate.read(OUT/"decision.json")
        assert phase=="full" and lock["sources"]==sources()
        promoted=lock["candidates"]
    elif phase=="full":
        lock=evaluate.read(OUT/"shortlist.json")
        assert lock["sources"]==sources()
        promoted=lock["candidates"]
    else:
        promoted=None
    q,g,ql,gl,paths,classes,coverage=evaluate.load_split(CACHE,split)
    group=defaultdict(list)
    for i,p in enumerate(paths["sketch"]):
        group[p.split("/")[2]].append(i)
    if phase=="pilot":
        idx=np.sort([i for ids in group.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
            ("latent-42/"+paths["sketch"][j]).encode()).digest())[:32]])
    else:
        idx=np.arange(len(ql))
    qp=[paths["sketch"][i] for i in idx]
    q={k:v[idx] for k,v in q.items()}
    ql=ql[idx]
    through=evaluate.read(CACHE/split/"ready.json")["through_chunk"]
    qlocal=read_patches(qp,through)
    glocal=read_patches(paths["photo"],through)
    self_test=match.pair(tuple(x[:2] for x in qlocal),tuple(x[:2] for x in qlocal))
    for metric in ("quadratic","gaussian"):
        assert (self_test[metric].diag()-1).abs().max()<1e-4
    assets=ROOT/"baselines/text601_k8_sum"
    text=TextQuery(assets/"constants.pt")
    bank=assets/"raw-text-bank.pt"
    check_file(bank,"c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e")
    words=torch.load(bank,weights_only=True,map_location="cuda")
    qw=(100*(q["native"]@F.normalize(words["source"].float(),dim=1).T)).softmax(1)
    gw=(100*(g["native"]@F.normalize(words["target"].float(),dim=1).T)).softmax(1)
    t=torch.cat([text.describe(x)[0] for x in q["native"].split(256)])
    reference_error=evaluate.reference_check(text,q["native"],t)
    hist=defaultdict(list)
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    for i in range(0,len(t),32):
        sl=slice(i,i+32)
        b=t[sl]@g["native"].T
        v=q["patch"][sl]@g["patch"].T
        w=qw[sl]@gw.T
        f=.75*b+.25*v
        scores={"baseline1":b,"previous":f,"public_word_factor":w*f,"words_only":w}
        chunks=defaultdict(list)
        for j in range(0,len(gl),192):
            local=match.pair(tuple(x[sl] for x in qlocal),tuple(x[j:j+192] for x in glocal))
            for k,s in local.items():
                chunks[k].append(s)
        for k,parts in chunks.items():
            s=torch.cat(parts,1)
            assert torch.isfinite(s).all() and s.abs().max()<1.0005
            scores[k+"/image"]=s
            scores[k+"/b1"]=.75*b+.25*s
            scores[k+"/words"]=w*scores[k+"/b1"]
        names=list(scores) if promoted is None else list(dict.fromkeys(["baseline1","previous","public_word_factor",
            "words_only","nearest/b1",*promoted,*[n.split("/")[0]+"/image" for n in promoted if "/" in n]]))
        for n in names:
            x=scores[n].cpu()
            if phase=="full" and (n=="baseline1" or split=="tuberlin" and n==lock["primary"]):
                m=evaluate.evaluate_batch(list(zip(x,ql[sl],strict=True)),gl,mk,pk)
            else:
                m=evaluate.batched_metrics(x,ql[sl],gl,mk,pk)
                if i==0:
                    one=evaluate.evaluate_batch([(x[0],ql[0])],gl,mk,pk)
                    assert (one[0]-m[0]).abs().max()<1e-6
            hist[n].append(m)
        if i%512==0:
            print(phase,split,i,round(time.monotonic()-started,2),flush=True)
    arr={n:torch.cat(v).numpy() for n,v in hist.items()}
    file=OUT/f"{phase}-{split}.npz"
    np.savez_compressed(file,**arr,query_index=idx,class_id=ql.numpy())
    result={n:(v.mean(0,dtype=np.float64)*100).tolist() for n,v in arr.items()}
    encode.write_json(file.with_suffix(".json"),{"sources":sources(),"phase":phase,"split":split,
        "queries":len(ql),"photos":len(gl),"coverage":coverage,"classes":classes,"scores":result,"seed":42,
        "npz_sha256":encode.sha(file),"patch_source":REGION_SHA,"b1_replay_error":reference_error,
        "hardware":torch.cuda.get_device_name(),"seconds":time.monotonic()-started})
    print(split,sorted([(round(x[0],3),n) for n,x in result.items()],reverse=True)[:6],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--split",choices=SPLITS)
    p.add_argument("--phase",choices=("pilot","full"),default="pilot")
    p.add_argument("--shortlist",action="store_true")
    a=p.parse_args()
    if a.shortlist:
        select()
    else:
        run(a.split,a.phase)
