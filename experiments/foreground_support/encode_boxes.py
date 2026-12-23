"""Encode the single localized object and its same-size center control separately."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from experiments.foreground_support import object_boxes
from experiments.text_visual_fusion import encode,evaluate
from tf_sbir.data import CLIP_MEAN,CLIP_STD,threaded_batches
from tf_sbir.text_visual_fusion import VisualReadouts,CHECKPOINT_SHA


ROOT=Path(__file__).resolve().parents[2]
CACHE=Path("/kaggle/working/text-query-visual-fusion/run")
REGIONS=Path("/kaggle/working/latent-evidence-sbir/regions")
REGION_SHA="ecb933d72e8925d14ce6ea89065a2f2acea6f6b0199dfedf5c765e80d7f047fa"
DEST=ROOT/"features"


class Crops:
    def __init__(self,names,boxes):
        self.names,self.boxes=names,boxes
    def __len__(self):
        return len(self.names)
    def __getitem__(self,i):
        with Image.open(CACHE/"pixels"/self.names[i]) as im:
            rgb=im.convert("RGB")
        crops=[rgb.crop(object_boxes.pixel_box(self.boxes[i],rgb.size,center=ctl)).resize(
               (224,224),Image.Resampling.BILINEAR) for ctl in (False,True)]
        return torch.from_numpy(np.stack([np.asarray(im) for im in crops]))


def source():
    return encode.sha(__file__)+encode.sha(object_boxes.__file__)


@torch.inference_mode()
def run(worker):
    torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    reader=VisualReadouts(next(Path("/kaggle/input").glob("*/*/clipvit32/ViT-B-32.pt")))
    mean=torch.tensor(CLIP_MEAN,device="cuda").view(1,3,1,1)
    sd=torch.tensor(CLIP_STD,device="cuda").view(1,3,1,1)
    DEST.mkdir(exist_ok=True)
    start=time.monotonic();total=0
    for n in range(worker,evaluate.read(CACHE/"staged.json")["chunks"],2):
        names=evaluate.read(CACHE/f"chunk-{n:04}.json")
        sig=(encode.rows_digest(names),CHECKPOINT_SHA,REGION_SHA,source())
        path=DEST/f"{n:04}.pt"
        if path.exists():
            assert tuple(torch.load(path,mmap=True,weights_only=True)["signature"])==sig
            continue
        reg=torch.load(REGIONS/f"{n:04}.pt",weights_only=True,mmap=True)
        assert reg["signature"]==[sig[0],CHECKPOINT_SHA,REGION_SHA]
        boxes,masks=object_boxes.boxes_and_masks(reg["vectors"],reg["mass"])
        masked=F.normalize((reg["vectors"].float()*(reg["mass"]*masks)[:,:,None]).sum(1),dim=1)
        buf={}
        for rgb in threaded_batches(Crops(names,boxes),40,2,True):
            x=rgb.flatten(0,1).cuda(non_blocking=True).permute(0,3,1,2).contiguous().float()/255.
            fields=reader((x-mean)/sd)
            for field in ("native","patch"):
                for j,name in enumerate(("object","center")):
                    buf.setdefault(name+"_"+field,[]).append(fields[field][j::2].cpu())
        data={k:torch.cat(v) for k,v in buf.items()}
        data["masked_patch"]=masked
        assert all(len(x)==len(names) and torch.isfinite(x).all() for x in data.values())
        temp=path.with_suffix(".partial")
        torch.save({"fields":data,"boxes":boxes,"signature":sig},temp);temp.replace(path)
        total+=len(names)
        if n%24<2: print(worker,n,total,round(time.monotonic()-start,1),flush=True)
    encode.write_json(DEST/f"worker-{worker}.json",{"rows":total,"device":torch.cuda.get_device_name(),
        "source":source(),"region_source":REGION_SHA,"checkpoint":CHECKPOINT_SHA,"seconds":time.monotonic()-start})


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--worker",type=int,required=True)
    run(p.parse_args().worker)
