"""Offline Kaggle: independent two-view gallery measurements."""
import sys,json,time,hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize
from torch.utils.data import DataLoader
P=Path('/kaggle/working/clip-rank');O=P/'gallery-mirror-identification'
for d in ('projector-controls','residual-evidence-audit','contour-occupancy','register-mechanism-audit'):
    sys.path.insert(0,str(P/d))
from native_clip import build_model
from data import load,CK
from dataset import Images
sys.path.insert(0,str(O))
from scoring import finish

@torch.inference_mode()
def main(split):
    assert P.is_dir();start=time.time();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    ck=torch.jit.load(CK,map_location='cpu');m=build_model(ck.state_dict()).cuda().float().eval();del ck
    m.requires_grad_(False)
    def digest():
        h=hashlib.sha256()
        for p in m.parameters():h.update(p.cpu().numpy().tobytes())
        return h.hexdigest()
    before=digest();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    _,ql,q=load('sketch',classes);paths,gl,g=load('photo',classes)
    ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:768]
    q=q[ix];ql=ql[ix];features=[];n=0
    for x in DataLoader(Images(paths),batch_size=128,num_workers=4,pin_memory=True):
        x=x.cuda();features.append(torch.stack([normalize(m.encode_image(v),dim=-1).cpu() for v in (x,x.flip([-1]))],1))
        n+=len(x)
        if n%4096==0:print('encoded',n,'seconds',time.time()-start,flush=True)
    feature=torch.cat(features);assert digest()==before and not torch.is_grad_enabled()
    assert all(not z.training for z in m.modules())
    assert all(p.grad is None and not p.requires_grad for p in m.parameters())
    checks=dict(parameter_sha256=before,native_cache_max_error=float((feature[:,0]-g).abs().max()),seconds_encoding=time.time()-start)
    torch.save(dict(features=feature,labels=gl),O/(split+'-features.pt'))
    finish(split,ix,ql,gl,q,g,feature,checks)

if __name__=='__main__':main(sys.argv[1])
