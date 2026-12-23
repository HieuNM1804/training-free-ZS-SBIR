"""Encode original-pixel rows using a frozen ViT-B/32, with an exact original-CLS replay."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.text_visual_fusion import encode as base
from experiments.text_visual_fusion import evaluate
from tf_sbir import dense_object as mechanism
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA,VisualReadouts,check_file


ROOT=Path(__file__).resolve().parents[2]
CACHE=Path("/kaggle/working/text-query-visual-fusion/run")
DATA=ROOT/"dense"
ASSETS=ROOT/"baselines/text601_k8_sum"


def signature():
    return base.sha(__file__)+base.sha(mechanism.__file__)+CHECKPOINT_SHA


@torch.inference_mode()
def run(worker):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    ck=next(Path("/kaggle/input").glob("*/*/clipvit32/ViT-B-32.pt"))
    reader=VisualReadouts(ck)
    path=ASSETS/"raw-text-bank.pt"
    check_file(path,"c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e")
    wordbank=torch.load(path,weights_only=True,map_location="cuda")
    mu=torch.tensor(CLIP_MEAN,device="cuda").view(1,3,1,1)
    sd=torch.tensor(CLIP_STD,device="cuda").view(1,3,1,1)
    DATA.mkdir(exist_ok=True)
    sig=signature()
    low=1.
    start=time.monotonic()
    for i in range(worker,evaluate.read(CACHE/"staged.json")["chunks"],2):
        rows=evaluate.read(CACHE/f"chunk-{i:04}.json")
        tgt=DATA/f"{i:04}.pt"
        stamp=(base.rows_digest(rows),sig)
        if tgt.exists():
            assert tuple(torch.load(tgt,mmap=True,weights_only=True)["signature"])==stamp
            continue
        native=torch.load(CACHE/f"features/{i:04}.pt",mmap=True,weights_only=True)["fields"]["native"]
        data={}
        for role,key in (("sketch","source"),("photo","target")):
            ids=[j for j,p in enumerate(rows) if p.split("/")[1]==role]
            if not ids:
                continue
            words=F.normalize(wordbank[key].float(),dim=1)
            offset=0
            dataset=base.Pixels(CACHE/"pixels",[rows[j] for j in ids])
            for raw in threaded_batches(dataset,64,2,True):
                x=raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255.
                out=mechanism.inspect(reader,(x-mu)/sd,words)
                dst=ids[offset:offset+len(x)]
                cos=(out["qk_cls"]*native[dst].cuda()).sum(1).min().item()
                low=min(low,cos)
                assert low>.99999
                for name,v in out.items():
                    if name not in data:
                        data[name]=torch.empty((len(rows),v.shape[1]),dtype=torch.float16)
                    assert torch.isfinite(v).all()
                    data[name][dst]=v.cpu().half()
                offset+=len(x)
            assert offset==len(ids)
        tmp=tgt.with_suffix(".partial")
        torch.save({"signature":stamp,"fields":data},tmp)
        tmp.replace(tgt)
        if i%24<2:
            print(worker,i,round(time.monotonic()-start,1),low,flush=True)
    assert all(not p.requires_grad for p in reader.visual.parameters())
    base.write_json(DATA/f"worker-{worker}.json",{"signature":sig,"min_native_replay_cosine":low,
        "hardware":torch.cuda.get_device_name(),"seconds":time.monotonic()-start})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--worker",type=int,required=True)
    run(p.parse_args().worker)
