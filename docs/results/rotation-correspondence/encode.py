"""Cache quarter-turn responses on the Kaggle two-T4 session."""
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader

BASE = Path('/kaggle/working/clip-rank')
CACHE = BASE / 'sketchy'
OUT = BASE / 'rotation-correspondence'
sys.path.insert(0, str(BASE))
from tu_encode import CK, Images

@torch.inference_mode()
def encode(rank):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = torch.jit.load(CK, map_location='cuda').eval()
    mean = torch.tensor([.48145466,.4578275,.40821073],device='cuda').view(1,3,1,1)
    std = torch.tensor([.26862954,.26130258,.27577711],device='cuda').view(1,3,1,1)
    start = time.monotonic()
    for role in ('sketch','photo'):
        for shard in (rank,rank+2):
            dest = OUT / f'{role}-{shard}.pt'
            if dest.exists(): continue
            names,original,_ = torch.load(CACHE / f'tu-{role}-{shard}.pt',weights_only=True)
            local = [CACHE/'input'/role/Path(x).parent.name/Path(x).name for x in names]
            loader = DataLoader(Images(local),batch_size=128,num_workers=2,pin_memory=True,
                                prefetch_factor=2,generator=torch.Generator().manual_seed(42))
            features=[]
            for raw in loader:
                x=raw.cuda(non_blocking=True).float().div_(255).sub_(mean).div_(std).half()
                rotated=[normalize(model.encode_image(torch.rot90(x,k,(-2,-1)).contiguous()).float()).half() for k in (1,2,3)]
                features.append(torch.stack(rotated,1).cpu())
            values=torch.cat([original.half()[:,None],torch.cat(features)],1)
            assert values.shape==(len(names),4,512) and torch.isfinite(values).all()
            temp=dest.with_suffix('.partial'); torch.save((names,values),temp);temp.replace(dest)
            print(json.dumps(dict(role=role,shard=shard,count=len(names),seconds=time.monotonic()-start)),flush=True)

if __name__=='__main__': encode(int(sys.argv[1]))
