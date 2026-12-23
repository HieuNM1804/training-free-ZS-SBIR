"""Store the public noun probabilities of existing CLIP heads without label inputs."""
import sys,json,time
from pathlib import Path
import torch
BASE=Path('/kaggle/working/clip-rank');OUT=BASE/'internal-report-audit'
sys.path.insert(0,str(BASE/'residual-evidence-audit'))
from native_clip import build_model
from study import CK
from audit import decompose

@torch.inference_mode()
def main(rank):
    torch.manual_seed(42);torch.set_num_threads(1)
    original=torch.jit.load(CK,map_location='cpu');model=build_model(original.state_dict()).cuda().eval();model.requires_grad_(False);del original
    banks={r:torch.load(BASE/f'{n}.pt',weights_only=True).cuda() for r,n in [('sketch','photo'),('photo','drawing')]}
    for role in ('sketch','photo'):
        for shard in (rank,rank+2):
            dest=OUT/f'alternate-{role}-{shard}.pt'
            if dest.exists():continue
            source=torch.load(BASE/'state-interchange'/f'{role}-{shard}.pt',weights_only=True)
            rows=[];start=time.monotonic()
            for i in range(0,len(source['tokens']),256):
                h,_,_=decompose(model.visual,source['tokens'][i:i+256].cuda())
                rows.append((100*(h@banks[role].T)).softmax(-1).half().cpu())
            value=dict(names=source['names'],probabilities=torch.cat(rows));temp=dest.with_suffix('.partial');torch.save(value,temp);temp.replace(dest)
            print(role,shard,len(source['names']),time.monotonic()-start,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
