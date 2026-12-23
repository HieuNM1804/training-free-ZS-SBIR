"""Factorial controls for a single support region, using the original whole-sketch B1 query."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.foreground_support import encode_boxes as features
from experiments.text_visual_fusion import encode,evaluate as base
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA,TextQuery,check_file


OUT=features.ROOT/"results"
SPLITS=("sketchy_1","sketchy_2","tuberlin")
BANK_SHA="c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e"
FORMULAS=("patch_only","text_only","untouched_text","object_text","one_gallery","text_patch_gallery",
          "name_only","name_text_only","name_untouched","name_object")


def sources():
    return {p.relative_to(features.ROOT).as_posix():encode.sha(p) for p in (Path(__file__),Path(features.__file__),
            Path(features.object_boxes.__file__),Path(base.__file__),features.ROOT/"tf_sbir/text_visual_fusion.py")}


def index(paths,n=32):
    groups={}
    for i,p in enumerate(paths): groups.setdefault(p.split("/")[2],[]).append(i)
    return np.sort([i for ids in groups.values() for i in sorted(ids,key=lambda j:hashlib.sha256(
           ("latent-42/"+paths[j]).encode()).digest())[:n]])


def read_crop(rows,split):
    paths=rows["sketch"]+rows["photo"]
    pos={n:i for i,n in enumerate(paths)}
    fields={}
    done=set()
    for n in range(base.read(features.CACHE/split/"ready.json")["through_chunk"]):
        manifest=base.read(features.CACHE/f"chunk-{n:04}.json")
        pairs=[(i,pos[x]) for i,x in enumerate(manifest) if x in pos]
        if not pairs:continue
        p=features.DEST/f"{n:04}.pt"
        for _ in range(900):
            if p.is_file():break
            time.sleep(1)
        data=torch.load(p,mmap=True,weights_only=True)
        assert tuple(data["signature"])==(encode.rows_digest(manifest),CHECKPOINT_SHA,features.REGION_SHA,features.source())
        src,dst=map(list,zip(*pairs));assert done.isdisjoint(dst);done.update(dst)
        for k,x in {**data["fields"],"boxes":data["boxes"]}.items():
            if k not in fields:fields[k]=torch.empty((len(paths),*x.shape[1:]),dtype=x.dtype)
            fields[k][dst]=x[src]
    assert len(done)==len(paths)
    nq=len(rows["sketch"])
    return {k:x[:nq].cuda() for k,x in fields.items()},{k:x[nq:].cuda() for k,x in fields.items()}


def score_names(views):
    names=["baseline1","previous","swap_photo_patch","shared_patch","shared_delivery","shared_native","text_on_patch","text_on_delivery"]
    return names+[v+"/"+f for v in views for f in FORMULAS]


def candidates():
    return (["previous","swap_photo_patch","shared_patch","shared_native","shared_delivery"]
          +["object/"+f for f in ("untouched_text","object_text","one_gallery","text_patch_gallery","name_untouched","name_object")]
          +["whole/name_untouched"])


def shortlist():
    r=[base.read(OUT/f"pilot-{s}.json") for s in SPLITS[:2]]
    assert all(x["sources"]==sources() for x in r)
    scores={n:np.mean([x["scores"][n] for x in r],axis=0).tolist() for n in candidates()}
    simple=max((n for n in scores if "name_" not in n),key=lambda n:tuple(scores[n]))
    named=max((n for n in scores if "name_" in n),key=lambda n:tuple(scores[n]))
    selected=list(dict.fromkeys(["previous",simple,named,"whole/name_untouched"]))
    encode.write_json(OUT/"shortlist.json",{"sources":sources(),"candidates":selected,"scores":scores,
        "inputs":[encode.sha(OUT/f"pilot-{s}.json") for s in SPLITS[:2]]})
    print(selected,flush=True)


def controls(selected):
    controls=["baseline1","previous","whole/name_untouched","whole/name_only","whole/name_text_only"]
    for n in selected:
        if n.startswith("object/"):
            formula=n.split("/")[1]
            controls.extend(["center/"+formula,"object/text_only","object/patch_only"])
            if formula.startswith("name"):controls+=["object/name_only","object/name_text_only","object/object_text"]
    return list(dict.fromkeys(controls+selected))


@torch.inference_mode()
def run(split,phase,original_only=False):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    start=time.monotonic()
    q,g,ql,gl,rows,classes,coverage=base.load_split(features.CACHE,split)
    idx=index(rows["sketch"]) if phase=="pilot" and split!="seen" else np.arange(len(ql))
    q={k:v[idx] for k,v in q.items()};ql=ql[idx]
    rows={**rows,"sketch":[rows["sketch"][i] for i in idx]}
    if original_only: views=["whole"]
    else: views=["whole","object","center"]
    if phase=="pilot":
        assert split!="tuberlin"
        names=score_names(views)
    elif split=="tuberlin":
        decision=base.read(OUT/"decision.json")
        assert decision["foreground_sources"]==sources()
        names=controls(decision["tu_foreground"])
    else:
        pr=base.read(OUT/"shortlist.json"); assert pr["sources"]==sources()
        names=controls(pr["candidates"])
    qviews={"whole":(q["native"],q["patch"])}
    gviews={"whole":(g["native"],g["patch"])}
    areas={}
    if not original_only:
        lcq,lcg=read_crop(rows,split)
        for v in ("object","center"):
            qviews[v]=(lcq[v+"_native"],lcq[v+"_patch"])
            gviews[v]=(lcg[v+"_native"],lcg[v+"_patch"])
        for role,d in (("sketch",lcq),("photo",lcg)):
            boxes=d["boxes"].float();frac=(boxes[:,2:]-boxes[:,:2]).prod(1)/49
            areas[role]={"mean_fraction":frac.mean().item(),"median_fraction":frac.median().item(),
                         "whole_fraction":frac.eq(1).float().mean().item()}
    mdl=TextQuery(base.ATOM_BANK)
    t=torch.cat([mdl.describe(x)[0] for x in q["native"].split(128)])
    bankfile=features.ROOT/"baselines/text601_k8_sum/raw-text-bank.pt"
    check_file(bankfile,BANK_SHA)
    words=torch.load(bankfile,map_location="cuda",weights_only=True)
    rawq=F.normalize(words["source"].float(),dim=1)
    rawg=F.normalize(words["target"].float(),dim=1)
    # Fixed native logit scale of the published CLIP checkpoint, verified by the aggregate replay.
    wordq={v:(100.*(qviews[v][0]@rawq.T)).softmax(1) for v in views}
    wordg={v:(100.*(gviews[v][0]@rawg.T)).softmax(1) for v in views}
    hist={n:[] for n in names}
    mk,pk=(200,200) if split=="sketchy_2" else (0,100)
    for lo in range(0,len(idx),64):
        sl=slice(lo,lo+64)
        b=t[sl]@g["native"].T
        pv=q["patch"][sl]@g["patch"].T
        txtp=t[sl]@g["patch"].T
        txtd=t[sl]@g["delivery"].T
        mix=F.normalize(.75*t[sl]+.25*q["patch"][sl],dim=1)
        table={"baseline1":b,"previous":.75*b+.25*pv,"text_on_patch":txtp,"text_on_delivery":txtd,
               "swap_photo_patch":.75*txtp+.25*(q["patch"][sl]@g["native"].T),
               "shared_patch":mix@g["patch"].T,"shared_native":mix@g["native"].T,"shared_delivery":mix@g["delivery"].T}
        for view in views:
            qn,qr=qviews[view];gn,gr=gviews[view]
            vv=qr[sl]@gr.T
            bt=t[sl]@gn.T
            common=wordq[view][sl]@wordg[view].T
            old=.75*b+.25*vv
            localized=.75*bt+.25*vv
            y={"patch_only":vv,"text_only":bt,"untouched_text":old,"object_text":localized,
               "one_gallery":F.normalize(.75*t[sl]+.25*qr[sl],dim=1)@gn.T,
               "text_patch_gallery":F.normalize(.75*t[sl]+.25*qr[sl],dim=1)@gr.T,
               "name_only":common,"name_text_only":common*bt,"name_untouched":common*old,"name_object":common*localized}
            table.update({view+"/"+k:a for k,a in y.items() if view+"/"+k in hist})
        for n in names:
            sims=table[n].cpu()
            exact=phase=="full" and (n=="baseline1" or split=="tuberlin" and n==decision["primary"])
            if exact:
                m=base.evaluate_batch(list(zip(sims,ql[sl],strict=True)),gl,mk,pk)
            else:
                m=base.batched_metrics(sims,ql[sl],gl,mk,pk)
                if lo==0:
                    canon=base.evaluate_batch([(sims[0],ql[sl][0])],gl,mk,pk)
                    assert (canon[0]-m[0]).abs().max()<1e-6
            hist[n].append(m)
    arrays={n:torch.cat(x).numpy() for n,x in hist.items()}
    mark="original-" if original_only else ""
    file=OUT/f"{mark}{phase}-{split}.npz"
    np.savez_compressed(file,**arrays,query_index=idx,class_id=ql.numpy())
    scores={n:(x.mean(0,dtype=np.float64)*100).tolist() for n,x in arrays.items()}
    encode.write_json(file.with_suffix(".json"),{"sources":sources(),"split":split,"phase":phase,"scores":scores,
        "areas":areas,"queries":len(idx),"photos":len(gl),"classes":classes,"coverage":coverage,
        "npz_sha256":encode.sha(file),"seconds":time.monotonic()-start,"hardware":torch.cuda.get_device_name()})
    print(split,sorted([(round(v[0],3),n) for n,v in scores.items()],reverse=True)[:9],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--phase",choices=("pilot","full"),default="pilot")
    parser.add_argument("--split",choices=("seen",)+SPLITS)
    parser.add_argument("--original-only",action="store_true")
    parser.add_argument("--shortlist",action="store_true")
    a=parser.parse_args()
    if a.shortlist:shortlist()
    else:run(a.split,a.phase,a.original_only)
