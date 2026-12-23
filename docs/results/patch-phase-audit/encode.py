"""Measure circular image translations and a position-compensated control."""
import json
import sys
from pathlib import Path
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
BASE=Path('/kaggle/working/clip-rank')
CACHE=BASE/'sketchy'
OUT=BASE/'patch-phase-audit'
sys.path.insert(0,str(BASE))
sys.path.insert(0,str(BASE/'residual-evidence-audit'))
from tu_encode import CK,Images
from native_clip import build_model

def encode(visual,image,position):
    x=visual.conv1(image).reshape(len(image),768,49).permute(0,2,1)
    cls=visual.class_embedding.to(x.dtype).expand(len(x),1,-1)
    x=visual.ln_pre(torch.cat((cls,x),1)+position)
    h=visual.transformer(x.permute(1,0,2))[0]
    return normalize((visual.ln_post(h)@visual.proj).float(),dim=-1)

@torch.inference_mode()
def main(rank):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    checkpoint=torch.jit.load(CK,map_location='cpu')
    model=build_model(checkpoint.state_dict()).cuda().eval()
    model.requires_grad_(False)
    del checkpoint
    visual=model.visual
    pos=visual.positional_embedding.half()
    compensated=torch.cat((pos[:1],pos[1:].reshape(7,7,768).roll(1,1).reshape(49,768)),0)
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda').view(1,3,1,1)
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda').view(1,3,1,1)
    for role in ('sketch','photo'):
        for shard in (rank,rank+2):
            dest=OUT/f'{role}-{shard}.pt'
            if dest.exists():continue
            names,_,_=torch.load(CACHE/f'tu-{role}-{shard}.pt',weights_only=True)
            paths=[CACHE/'input'/role/Path(n).parent.name/Path(n).name for n in names]
            loader=DataLoader(Images(paths),batch_size=128,num_workers=2,pin_memory=True,
                prefetch_factor=2,generator=torch.Generator().manual_seed(42))
            rows=[]
            checks=[]
            for raw in loader:
                image=raw.cuda(non_blocking=True).float().div_(255).sub_(mean).div_(std).half()
                features=[encode(visual,image.roll(shift,-1),pos) for shift in (0,-16,16,32)]
                if len(rows)==0:
                    control=encode(visual,image.roll(32,-1),compensated)
                    error=float((features[0]-control).abs().max())
                    checks.append(error)
                    assert (features[0]*control).sum(1).min()>.9999
                rows.append(torch.stack(features,1).half().cpu())
            temp=dest.with_suffix('.partial')
            torch.save(dict(names=names,features=torch.cat(rows),shifts=[0,-16,16,32],checks=checks),temp)
            temp.replace(dest)
            print(role,shard,len(names),max(checks),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
