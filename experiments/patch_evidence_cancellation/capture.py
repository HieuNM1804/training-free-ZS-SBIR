"""Compute exact endpoint differences and single-image lexical readouts at true patch locations."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import patch_logit_evidence as method
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA,VisualReadouts,check_file


ROOT=Path(__file__).resolve().parents[2]
CACHE=Path("/kaggle/working/text-query-visual-fusion/run")
DEST=ROOT/"local-evidence"
REF=Path("/kaggle/working/fixed-photo-reference-sbir/results-standard-rows")


def signature():
    return encode.sha(__file__)+encode.sha(method.__file__)+CHECKPOINT_SHA


@torch.inference_mode()
def run(worker):
    torch.manual_seed(42);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ck=next(Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32").rglob("ViT-B-32.pt"))
    reader=VisualReadouts(ck)
    file=ROOT/"baselines/text601_k8_sum/raw-text-bank.pt"
    check_file(file,"c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e")
    bank=torch.load(file,map_location="cuda",weights_only=True)
    mu=torch.tensor(CLIP_MEAN,device="cuda").view(1,3,1,1);sd=torch.tensor(CLIP_STD,device="cuda").view(1,3,1,1)
    DEST.mkdir(exist_ok=True)
    low=1.;max_error=0.;compressed_error=0.
    start=time.monotonic()
    for n in range(worker,evaluate.read(CACHE/"staged.json")["chunks"],2):
        paths=evaluate.read(CACHE/f"chunk-{n:04}.json");sig=(encode.rows_digest(paths),signature())
        f=DEST/f"{n:04}.pt"
        if f.exists():
            assert tuple(torch.load(f,mmap=True,weights_only=True)["signature"])==sig
            continue
        base=torch.load(CACHE/f"features/{n:04}.pt",weights_only=True,mmap=True)["fields"]
        fields={}
        for role,key in (("sketch","source"),("photo","target")):
            ids=[i for i,p in enumerate(paths) if p.split("/")[1]==role]
            if not ids:continue
            data=encode.Pixels(CACHE/"pixels",[paths[i] for i in ids]);offset=0
            words=F.normalize(bank[key].float(),dim=1)
            for raw in threaded_batches(data,48,2,True):
                x=raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255.
                nul,native,deltas,values,err=method.decompose(reader,(x-mu)/sd)
                dst=ids[offset:offset+len(x)]
                low=min(low,float((native*base["native"][dst].cuda()).sum(1).min()))
                low=min(low,float((F.normalize(values.sum(1),dim=1)*base["patch"][dst].cuda()).sum(1).min()))
                assert low>.99999
                outs,z=method.noun_evidence(native,deltas,values,words)
                outs["directions"]=z.half();outs["null"]=nul
                replay=nul+outs["variation"][:,None]*(outs["mass"][:,:,None]*outs["directions"].float()).sum(1)
                compressed_error=max(compressed_error,float((replay-native).abs().max()))
                assert compressed_error<.0004
                for name,v in outs.items():
                    if name not in fields:fields[name]=torch.empty((len(paths),*v.shape[1:]),dtype=v.dtype)
                    fields[name][dst]=v.cpu()
                max_error=max(max_error,float(err));offset+=len(x)
            assert offset==len(ids)
        tmp=f.with_suffix(".partial");torch.save({"signature":sig,"fields":fields},tmp);tmp.replace(f)
        if n%24<2:print(worker,n,round(time.monotonic()-start,1),low,max_error,compressed_error,flush=True)
    encode.write_json(DEST/f"worker-{worker}.json",{"source":signature(),"minimum_replay_cosine":low,
        "max_additive_element_error":max_error,"max_fp16_direction_replay_error":compressed_error,
        "hardware":torch.cuda.get_device_name(),"seconds":time.monotonic()-start})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--worker",type=int,required=True);run(p.parse_args().worker)
