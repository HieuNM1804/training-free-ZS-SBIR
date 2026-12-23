"""Save the exact two additive inputs to the final nonlinear CLS readout from original images."""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.text_visual_fusion import encode,evaluate
from tf_sbir import patch_context as mechanism
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches
from tf_sbir.text_visual_fusion import CHECKPOINT_SHA,VisualReadouts


ROOT=Path(__file__).resolve().parents[2]
CACHE=Path("/kaggle/working/text-query-visual-fusion/run")
DEST=ROOT/"carriers"
REF=Path("/kaggle/working/fixed-photo-reference-sbir/results-standard-rows")
CK=Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt")


def signature():
    return encode.sha(mechanism.__file__)+encode.sha(__file__)+CHECKPOINT_SHA


@torch.inference_mode()
def run(worker):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    ck=CK if CK.is_file() else next(CK.parent.rglob("ViT-B-32.pt"))
    reader=VisualReadouts(ck)
    mu=torch.tensor(CLIP_MEAN,device="cuda").view(1,3,1,1)
    sd=torch.tensor(CLIP_STD,device="cuda").view(1,3,1,1)
    DEST.mkdir(exist_ok=True)
    started=time.monotonic()
    low=[1.,1.]
    n=worker
    while True:
        manifest=CACHE/f"chunk-{n:04}.json"
        if not manifest.exists():
            staged=CACHE/"staged.json"
            if staged.exists() and n>=evaluate.read(staged)["chunks"]:
                break
            time.sleep(2)
            continue
        baseline=CACHE/"features"/f"{n:04}.pt"
        if not baseline.exists():
            time.sleep(2)
            continue
        paths=evaluate.read(manifest)
        sig=(encode.rows_digest(paths),signature())
        file=DEST/f"{n:04}.pt"
        if file.exists():
            assert tuple(torch.load(file,mmap=True,weights_only=True)["signature"])==sig
            n+=2
            continue
        saved=torch.load(baseline,mmap=True,weights_only=True)["fields"]
        ctx,patch=[],[]
        i=0
        for raw in threaded_batches(encode.Pixels(CACHE/"pixels",paths),80,2,True):
            x=raw.cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255.
            c,p=mechanism.separate(reader,(x-mu)/sd)
            sl=slice(i,i+len(c))
            h=c+p
            last=reader.blocks[-1]
            reconstructed=F.normalize(reader.visual.ln_post(h+last.mlp(last.ln_2(h)))@reader.visual.proj,dim=1)
            actual_patch=F.normalize(p@reader.visual.proj,dim=1)
            for j,(f,expected) in enumerate(((reconstructed,saved["native"][sl]),(actual_patch,saved["patch"][sl]))):
                low[j]=min(low[j],float((f*expected.cuda()).sum(1).min()))
            assert min(low)>.99999
            ctx.append(c.cpu());patch.append(p.cpu())
            i+=len(c)
        assert i==len(paths)
        tmp=file.with_suffix(".partial")
        torch.save({"signature":sig,"carrier":torch.cat(ctx),"message":torch.cat(patch)},tmp)
        tmp.replace(file)
        if n%24<2:print(worker,n,low,round(time.monotonic()-started,1),flush=True)
        n+=2
    encode.write_json(DEST/f"encoder-{worker}.json",{"min_native_patch_cosine":low,"gpu":torch.cuda.get_device_name(),
        "signature":signature(),"seed":42,"seconds":time.monotonic()-started})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--worker",type=int,required=True)
    run(p.parse_args().worker)
