"""Freeze one unlabeled reference per original photo row. Content hashes are audit data only."""

import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from experiments.text_visual_fusion import encode,evaluate


ROOT=Path(__file__).resolve().parents[2]
OLD=Path("/kaggle/working/text-query-visual-fusion/run")
DEST=ROOT/"results-standard-rows"
SPLITS=("sketchy_1","sketchy_2","tuberlin")
SEEN="e15de7567f30821aa5fccc257976fa6cb82048d790085da08e898902b89cc2b4"


def pixhash(p):
    with (OLD/"pixels"/p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def row_id(name, occurrence=0):
    return hashlib.sha256((name+"\0"+str(occurrence)).encode("utf-8")).hexdigest()


def freeze():
    DEST.mkdir(exist_ok=True,parents=True)
    seen=evaluate.read(OLD/"seen/rows.json");assert encode.rows_digest(seen)==SEEN
    refs=[n for n in seen if n.split("/")[1]=="photo"];assert len(refs)==4096
    tested=sorted(set().union(*(set(evaluate.read(OLD/s/"rows.json")) for s in SPLITS)))
    with ThreadPoolExecutor(4) as pool:
        rh=list(pool.map(pixhash,refs))
        th=set(pool.map(pixhash,tested))
    # All rows, including identical files and overlaps, keep their original multiplicity and order.
    counts=Counter()
    order=[]
    pos=defaultdict(list)
    for i,name in enumerate(refs):
        order.append(row_id(name,counts[name]))
        counts[name]+=1
        pos[name].append(i)
    fields={k:torch.empty((len(order),512)) for k in ("native","patch")}
    done=set()
    for i in range(evaluate.read(OLD/"seen/ready.json")["through_chunk"]):
        names=evaluate.read(OLD/f"chunk-{i:04}.json")
        src,dst=[],[]
        for j,name in enumerate(names):
            for irow in pos.get(name,()):
                src.append(j);dst.append(irow)
        if not src:continue
        data=torch.load(OLD/"features"/f"{i:04}.pt",weights_only=True,mmap=True)
        assert data["signature"][0]==encode.rows_digest(names)
        for k in fields:fields[k][dst]=data["fields"][k][src]
        done.update(dst)
    assert len(done)==len(refs)==len(order) and all(torch.isfinite(x).all() for x in fields.values())
    bank=DEST/"anchors.pt"
    torch.save({**fields,"ids":order},bank)
    encode.write_json(DEST/"anchors.json",{"original":len(refs),"rows":len(order),"seen_manifest":SEEN,
        "reference_id_sha256":encode.rows_digest(order),"bank_sha256":encode.sha(bank),"official_individual_files":len(tested),
        "reference_rows_with_test_identical_bytes":sum(h in th for h in rh),"duplicates_within_seen":len(rh)-len(set(rh)),
        "ref_row_ids":order,"ref_content_sha256":rh,"ordered_paths_sha256":encode.rows_digest(refs),
        "rows_excluded":0,"source":encode.sha(__file__),"used_photo_labels":False,"used_seen_sketches":False})
    print("frozen",len(order),"rows excluded",0,flush=True)


if __name__=="__main__": freeze()
