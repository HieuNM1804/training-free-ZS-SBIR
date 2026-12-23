"""Stage public RGB inputs and the pre-L2 native ViT-B/32 output in a Kaggle shared-memory cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import Resize

from gain_budget import all_paths
from geometry import p


SHARED = Path("/dev/shm/rival-clip-images")
WEIGHTS = Path("/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt")
CHANNEL_MEAN = (.48145466,.4578275,.40821073)
CHANNEL_STD = (.26862954,.26130258,.27577711)
SCALE = Resize((224,224))


def configure():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


def initialize():
    SHARED.mkdir(parents=True,exist_ok=True)
    manifest={}
    for role in ("photo","sketch"):
        paths=all_paths(role)
        text=json.dumps(paths,ensure_ascii=False,separators=(",",":")).encode()
        (SHARED/f"{role}-paths.json").write_bytes(text)
        manifest[role]={"items":len(paths),"path_sha256":hashlib.sha256(text).hexdigest()}
        shapes={"pixels":((len(paths),3,224,224),"uint8"),"raw":((len(paths),512),"float16")}
        if role=="sketch":
            shapes["flip"]=((len(paths),512),"float16")
        for name,(shape,dtype) in shapes.items():
            path=SHARED/f"{role}-{name}.npy"
            if path.is_file():
                arr=np.load(path,mmap_mode="r")
                if arr.shape!=shape or arr.dtype!=np.dtype(dtype):
                    raise ValueError("Incompatible pixel cache at "+str(path))
            else:
                arr=np.lib.format.open_memmap(path,mode="w+",dtype=dtype,shape=shape)
            del arr
    (SHARED/"manifest.json").write_text(json.dumps(manifest))
    print(json.dumps(manifest),flush=True)


def thumbnail(path):
    with Image.open(path) as source:
        data=np.asarray(SCALE(source.convert("RGB")),dtype=np.uint8)
    return data.transpose(2,0,1)


def to_clip(batch,device="cuda"):
    x=batch.to(device=device,dtype=torch.float32).div_(255.)
    mean=x.new_tensor(CHANNEL_MEAN)[None,:,None,None]
    std=x.new_tensor(CHANNEL_STD)[None,:,None,None]
    return ((x-mean)/std).half()


@torch.inference_mode()
def prepare_part(part):
    configure()
    model=torch.jit.load(str(WEIGHTS),map_location="cuda").eval()
    report={}
    with ThreadPoolExecutor(max_workers=6) as workers:
        for role in ("photo","sketch"):
            paths=json.loads((SHARED/f"{role}-paths.json").read_bytes())
            ids=np.arange(part,len(paths),4)
            old_paths,old,old_flip=torch.load(p/f"{role}-{part}.pt",map_location="cpu",weights_only=True)
            if [paths[i] for i in ids]!=old_paths:
                raise ValueError("Path order differs from the verified ViT-B/32 cache")
            pixels=np.load(SHARED/f"{role}-pixels.npy",mmap_mode="r+")
            raw=np.load(SHARED/f"{role}-raw.npy",mmap_mode="r+")
            flip=np.load(SHARED/"sketch-flip.npy",mmap_mode="r+") if role=="sketch" else None
            min_cos=1.
            max_err=0.
            for j in range(0,len(ids),192):
                take=ids[j:j+192]
                x=np.stack(list(workers.map(thumbnail,(paths[i] for i in take))))
                pix=torch.from_numpy(x)
                pixels[take]=x
                input_tensor=to_clip(pix)
                v=model.encode_image(input_tensor)
                raw[take]=v.half().cpu().numpy()
                original=old[j:j+len(take)].cuda().float()
                z=torch.nn.functional.normalize(v.float())
                min_cos=min(min_cos,(z*original).sum(1).min().item())
                max_err=max(max_err,(z-original).abs().max().item())
                if flip is not None:
                    vf=model.encode_image(input_tensor.flip([-1]))
                    flip[take]=vf.half().cpu().numpy()
                    zf=torch.nn.functional.normalize(vf.float()).half().float()
                    of=old_flip[j:j+len(take)].cuda().float()
                    min_cos=min(min_cos,torch.nn.functional.cosine_similarity(zf,of).min().item())
            if min_cos<.9999:
                raise ValueError(f"Staged pixels changed the native encoder alignment: {role}, {min_cos}")
            pixels.flush()
            raw.flush()
            if flip is not None:
                flip.flush()
            report[role]={"items":len(ids),"min_cosine_to_baseline":min_cos,"max_abs_error_original":max_err}
            print(json.dumps({role:report[role]}),flush=True)
    report["code_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report["visible_gpu"]=os.environ.get("CUDA_VISIBLE_DEVICES")
    dest=SHARED/f"ready-{part}.json"
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report))
    tmp.replace(dest)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("init","0","1","2","3"))
    args=parser.parse_args()
    if args.stage=="init":
        initialize()
    else:
        prepare_part(int(args.stage))
