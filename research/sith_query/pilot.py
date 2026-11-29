"""Frozen SITH query-task pilot; numerical work runs only on Kaggle."""
import json,sys,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'sith-query-task-control'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
from sparse import verify
from decomposition import prepare,gains,global_gains
from intervention import SpectralIntervention,explicit_check
from scoring import finish

@torch.inference_mode()
def main(split):
    begin=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    paths=[paths[i] for i in ix];ql=ql[ix];q=q[ix].cuda();g=g.cuda()
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    candidates=(100*q@t.T).softmax(2).mean(1).topk(16,dim=-1).indices
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();solver_check=verify();parts,audit=prepare(m,u,g.mean(0))
    algebra_error=max(explicit_check(part) for part in parts.values())
    global_gain=global_gains(parts,u);op=SpectralIntervention(m,parts)
    rows={k:[] for k in ('native','identity','global','query','permuted')};offset=0;gates=[]
    for x in DataLoader(Images(paths),batch_size=32,num_workers=2):
        x=x.cuda();active=gains(parts,u,candidates[offset:offset+len(x)])
        gates.append(torch.stack(list(active.values())).flatten().cpu())
        settings={'native':None,'identity':{k:torch.ones_like(v) for k,v in active.items()},'global':global_gain,'query':active,'permuted':{k:v.roll(7,-1) for k,v in active.items()}}
        for key,setting in settings.items():
            op.set(setting)
            z=torch.stack([normalize(m.encode_image(view).float(),dim=1) for view in (x,x.flip([-1]))],1)
            rows[key].append(z.cpu())
        offset+=len(x)
    op.close();assert before==digest() and not torch.is_grad_enabled()
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())
    finish(split,ix,ql,gl,q,g,t,u,rows,gates,dict(solver=solver_check,algebra_error=algebra_error,decomposition=audit,parameter_sha256=before,seconds_encoding=time.time()-begin))

if __name__=='__main__':main(sys.argv[1])
