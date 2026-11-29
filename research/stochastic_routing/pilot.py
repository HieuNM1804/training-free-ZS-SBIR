"""Kaggle-only frozen routing pilot: two views, sixteen seeded draws."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'stochastic-routing-control'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):
    sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
sys.path.insert(0,str(O))
from intervention import RoutingDropout
from checks import check_routes
from scoring import finish

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir()
    begin=time.time();torch.set_num_threads(1);torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    paths=[paths[i] for i in ix];ql=ql[ix];q=q[ix];g=g.cuda()
    t=torch.load(P/'drawing.pt',weights_only=True).float().cuda()
    u=torch.load(P/'photo.pt',weights_only=True).float().cuda()
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();op=RoutingDropout(m);features=[];native=[];offset=0;checks={}
    for x in DataLoader(Images(paths),batch_size=32,num_workers=2,pin_memory=True):
        x=x.cuda();ids=ix[offset:offset+len(x)].tolist()
        if not checks:checks=check_routes(m,op,x[:3],ids[:3])
        op.set()
        native.append(torch.stack([normalize(m.encode_image(v),dim=1) for v in (x,x.flip([-1]))],1).cpu())
        draws=[]
        for draw in range(16):
            views=[]
            for view,v in enumerate((x,x.flip([-1]))):
                op.set(draw,ids,view)
                views.append(normalize(m.encode_image(v),dim=1))
            draws.append(torch.stack(views,1).cpu())
        features.append(torch.stack(draws,1));offset+=len(x)
        print('encoded',offset,'seconds',round(time.time()-begin,2),flush=True)
    op.close()
    assert before==digest() and not torch.is_grad_enabled()
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())
    assert all(not module.training for module in m.modules())
    checks.update(parameter_sha256=before,direct_attention_error=op.direct_error,seconds_encoding=time.time()-begin)
    finish(split,ix,ql,gl,q,g,t,u,torch.cat(native),torch.cat(features),checks)

if __name__=='__main__':main(sys.argv[1])
