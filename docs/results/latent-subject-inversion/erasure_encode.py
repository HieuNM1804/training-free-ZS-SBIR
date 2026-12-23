"""Measure a categorical observation channel under reproducible patch erasure."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');S=P/'sketchy';OUT=P/'latent-subject-inversion'
sys.path.insert(0,str(P));sys.path.insert(0,str(P/'residual-evidence-audit'))
from native_clip import build_model
from tu_encode import Images,CK

@torch.inference_mode()
def main(rank):
    torch.set_num_threads(1);torch.manual_seed(42)
    ck=torch.jit.load(CK,map_location='cpu');model=build_model(ck.state_dict()).cuda().eval();model.requires_grad_(False);del ck
    v=model.visual;photo=torch.load(P/'photo.pt',weights_only=True).cuda()
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda').view(1,3,1,1)
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda').view(1,3,1,1)
    for shard in (rank,rank+2):
        dest=OUT/f'erased-photo-{shard}.pt'
        if dest.exists():continue
        names,_,_=torch.load(S/f'tu-photo-{shard}.pt',weights_only=True)
        orders=[]
        for name in names:
            seed=int.from_bytes(hashlib.sha256(('42/'+str(Path(name).relative_to(Path(name).parents[2]))).encode()).digest()[:8],'little')
            rng=np.random.default_rng(seed);orders.append(np.stack([rng.permutation(49) for _ in range(3)]))
        orders=torch.tensor(np.stack(orders),device='cuda');paths=[S/'input/photo'/Path(n).parent.name/Path(n).name for n in names]
        loader=DataLoader(Images(paths),batch_size=128,num_workers=2,pin_memory=True,prefetch_factor=2,generator=torch.Generator().manual_seed(42))
        records={n:[] for n in (12,25,37)};offset=0;start=time.monotonic()
        for raw in loader:
            x=raw.cuda(non_blocking=True).float().div_(255).sub_(mean).div_(std).half();b=len(x)
            patch=v.conv1(x).reshape(b,768,49).permute(0,2,1)
            x=torch.cat((v.class_embedding.to(x.dtype).expand(b,1,-1),patch),1)+v.positional_embedding.to(x.dtype)
            x=v.ln_pre(x);index=torch.arange(b,device='cuda')[:,None]
            for keep in records:
                probability=torch.zeros(b,601,device='cuda')
                for view in range(3):
                    ids=orders[offset:offset+b,view,:keep]+1
                    seq=torch.cat((x[:,:1],x[index,ids]),1)
                    h=v.transformer(seq.permute(1,0,2))[0]
                    f=normalize((v.ln_post(h)@v.proj).float(),dim=1)
                    probability+=(100*(f@photo.T)).softmax(1)/3
                records[keep].append(probability.cpu())
            offset+=b
        temp=dest.with_suffix('.partial');torch.save(dict(names=names,probabilities={k:torch.cat(z) for k,z in records.items()},seed=42),temp);temp.replace(dest)
        print(shard,len(names),time.monotonic()-start,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
