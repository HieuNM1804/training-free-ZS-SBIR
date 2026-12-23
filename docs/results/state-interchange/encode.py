"""Record the untouched CLS residual stream at all twelve frozen visual blocks."""
import json, sys, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank'); S=P/'sketchy'; OUT=P/'state-interchange'
sys.path.insert(0,str(P))
from tu_encode import CK, Images
sys.path.insert(0,str(P/'residual-evidence-audit'))
from native_clip import build_model

@torch.inference_mode()
def main(rank):
    torch.manual_seed(42);torch.set_num_threads(1)
    original=torch.jit.load(CK,map_location='cpu');model=build_model(original.state_dict()).cuda().eval();model.requires_grad_(False);del original
    v=model.visual
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda').view(1,3,1,1)
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda').view(1,3,1,1)
    start=time.monotonic()
    for role in ('sketch','photo'):
        for shard in (rank,rank+2):
            dest=OUT/f'{role}-{shard}.pt'
            if dest.exists():continue
            names,base,_=torch.load(S/f'tu-{role}-{shard}.pt',weights_only=True)
            paths=[S/'input'/role/Path(n).parent.name/Path(n).name for n in names]
            loader=DataLoader(Images(paths),batch_size=128,num_workers=2,pin_memory=True,prefetch_factor=2,generator=torch.Generator().manual_seed(42))
            records=[];errors=[];cosines=[];pos=0
            for raw in loader:
                x=raw.cuda(non_blocking=True).float().div_(255).sub_(mean).div_(std).half()
                x=v.conv1(x).reshape(len(x),768,-1).permute(0,2,1)
                token=v.class_embedding.to(x.dtype)+torch.zeros(len(x),1,768,dtype=x.dtype,device=x.device)
                x=torch.cat((token,x),1)+v.positional_embedding.to(x.dtype)
                x=v.ln_pre(x).permute(1,0,2);states=[x[0].clone()]
                for layer,block in enumerate(v.transformer.resblocks):
                    if layer==11: prelast=x.permute(1,0,2).clone()
                    x=block(x);states.append(x[0].clone())
                final=normalize((v.ln_post(x[0])@v.proj).float(),dim=-1)
                ref=base[pos:pos+len(raw)].cuda();errors.append((final-ref).abs().max().item());cosines.append((final*ref).sum(-1).min().item());pos+=len(raw)
                records.append(prelast.half().cpu())
            assert min(cosines)>.999, min(cosines)
            temp=dest.with_suffix('.partial');torch.save(dict(names=names,tokens=torch.cat(records),max_error=max(errors),min_cosine=min(cosines)),temp);temp.replace(dest)
            print(json.dumps(dict(role=role,shard=shard,n=pos,max_error=max(errors),seconds=time.monotonic()-start)),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
