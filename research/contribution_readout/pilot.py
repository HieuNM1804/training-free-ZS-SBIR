"""Frozen contribution readout diagnostic, executed only on Kaggle."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'contribution-readout-control'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):
    sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
sys.path.insert(0,str(O))
from readout import ContributionReadout
from scoring import finish

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();begin=time.time();torch.set_num_threads(1)
    torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    qp,ql,q=load('sketch',classes);gp,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    qp=[qp[i] for i in ix];q=q[ix];ql=ql[ix]
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();op=ContributionReadout(m);outputs={};checks={}
    for role,paths,bank,cached in (('sketch',qp,t,q),('photo',gp,u,g)):
        post=[];native=[];n=0
        for x in DataLoader(Images(paths),batch_size=128,num_workers=4,pin_memory=True):
            x=x.cuda();views=(x,x.flip([-1])) if role=='sketch' else (x,)
            fp=[];nf=[]
            for v in views:
                nf.append(normalize(m.encode_image(v),dim=-1));fp.append((100*op.feature@bank.T).softmax(-1))
            post.append(torch.stack(fp,1).mean(1).cpu());nf=torch.stack(nf,1) if role=='sketch' else nf[0]
            native.append(nf.cpu());n+=len(x)
            if n%2048==0:print(role,n,round(time.time()-begin,2),flush=True)
        native=torch.cat(native);checks[role+'_native_cache_max_error']=(native-cached).abs().max().item()
        outputs[role]=torch.cat(post)
        outputs[role+'_native']=(100*native.cuda()@bank.T).softmax(-1)
        if role=='sketch':outputs[role+'_native']=outputs[role+'_native'].mean(1)
        outputs[role+'_native']=outputs[role+'_native'].cpu()
    op.close();assert before==digest()
    assert not torch.is_grad_enabled() and all(not x.training for x in m.modules())
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())
    checks.update(parameter_sha256=before,decomposition_max_error=op.max_error,seconds_encoding=time.time()-begin)
    finish(split,ix,ql,gl,q,g,t,u,outputs,checks)

if __name__=='__main__':main(sys.argv[1])
