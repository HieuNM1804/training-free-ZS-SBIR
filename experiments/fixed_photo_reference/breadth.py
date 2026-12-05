"""Expand the allowed seen-photo reference to disjoint Sketchy training categories; retain every row."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import time

import torch
from nltk.corpus import wordnet

from experiments.fixed_photo_reference import bank,extend
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.data import CLIP_MEAN,CLIP_STD,UNSEEN_CLASSES,threaded_batches
from tf_sbir.text_visual_fusion import VisualReadouts


def prepare():
    small=evaluate.read(bank.DEST/"larger-manifest.json")
    existing=set(small["ids"])
    held=set().union(*(set(UNSEEN_CLASSES[s]) for s in bank.SPLITS))
    key=lambda s:re.sub("[^a-z0-9]","",s.casefold())
    syn=lambda s:{n.name() for n in wordnet.synsets(re.sub("[- ]","_",s.lower()),pos=wordnet.NOUN)}
    # Taxonomy is used solely to audit eligibility of the seen/reference partition.
    avoid_names={key(s) for s in held}
    avoid_senses=set().union(*(syn(s) for s in held))
    root=next(Path("/kaggle/input").glob("*/*/sketchy/Sketchy"))/"photo"
    categories=sorted(p.name for p in root.iterdir() if p.is_dir() and key(p.name) not in avoid_names
                      and not syn(p.name)&avoid_senses and p.name!="motorcycle")
    selected=sorted(p for c in categories for p in (root/c).iterdir() if p.is_file())
    def register(path):
        name="sketchy/photo/"+path.relative_to(root).as_posix()
        identity=bank.row_id(name)
        if identity not in existing:
            dest=extend.STAGE/identity
            if not dest.is_file():
                tmp=dest.with_suffix(".temporary")
                tmp.write_bytes(path.read_bytes());tmp.replace(dest)
        return name,identity
    with ThreadPoolExecutor(12) as pool:items=list(pool.map(register,selected))
    ids=[i for _,i in items]
    assert existing.issubset(ids) and len(ids)==len(selected) and len(set(ids))==len(ids)
    encode.write_json(bank.DEST/"broad-manifest.json",{"eligible_categories":categories,
        "category_count":len(categories),"raw_files":len(selected),"rows":len(ids),"rows_excluded_for_duplicate_content":0,
        "ordered_paths_sha256":encode.rows_digest([n for n,_ in items]),"ids":ids,
        "additional":[i for i in ids if i not in existing],"previous_manifest":encode.sha(bank.DEST/"larger-manifest.json"),
        "source":encode.sha(__file__),"official_classes_used_only_for_partition":True,"class_names_not_used_by_scorer":True})
    print("broad archive",len(categories),len(ids),flush=True)


@torch.inference_mode()
def embed(rank):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ids=evaluate.read(bank.DEST/"broad-manifest.json")["additional"][rank::2]
    reader=VisualReadouts(next(Path("/kaggle/input").glob("*/*/clipvit32/ViT-B-32.pt")))
    mu=torch.tensor(CLIP_MEAN,device="cuda").view(1,3,1,1)
    sd=torch.tensor(CLIP_STD,device="cuda").view(1,3,1,1)
    data={"native":[],"patch":[]}
    for raw in threaded_batches(extend.Photos(ids),96,2,True):
        x=raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255.
        part=reader((x-mu)/sd)
        for k in data:data[k].append(part[k].cpu())
    torch.save({"ids":ids,**{k:torch.cat(v) for k,v in data.items()}},bank.DEST/f"broad-extra-{rank}.pt")
    print(rank,len(ids),flush=True)


def merge():
    f=bank.DEST/"larger-anchors.json"
    for _ in range(900):
        if f.exists():break
        time.sleep(1)
    packs=[torch.load(bank.DEST/n,weights_only=True,mmap=True) for n in ("larger-anchors.pt","broad-extra-0.pt","broad-extra-1.pt")]
    manifest=evaluate.read(bank.DEST/"broad-manifest.json");wanted=manifest["ids"]
    ids=[n for part in packs for n in part["ids"]];pos={n:i for i,n in enumerate(ids)}
    index=[pos[n] for n in wanted]
    assert len(index)==len(ids)==manifest["raw_files"] and all(ids[j]==n for n,j in zip(wanted,index))
    data={k:torch.cat([p[k] for p in packs])[index] for k in ("native","patch")}
    assert all(torch.isfinite(v).all() and (v.norm(dim=1)-1).abs().max()<1e-5 for v in data.values())
    path=bank.DEST/"broad-anchors.pt";torch.save({"ids":wanted,**data},path)
    encode.write_json(bank.DEST/"broad-anchors.json",{"rows":len(index),"rows_excluded":0,
        "bank_sha256":encode.sha(path),"ordered_row_id_sha256":encode.rows_digest(wanted),
        "manifest":encode.sha(bank.DEST/"broad-manifest.json")})
    print("verified",len(index),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--worker",type=int);p.add_argument("--merge",action="store_true")
    a=p.parse_args()
    if a.merge:merge()
    elif a.worker is not None:embed(a.worker)
    else:prepare()
