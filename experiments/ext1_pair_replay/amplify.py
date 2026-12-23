"""Test unit-trace response of common and differential class contrasts, diagnostics only. No model reruns or input edits."""
import numpy as np,torch
from torch.nn.functional import normalize
from experiments.ext1_visual_error_audit import weight_diagnostic as wd
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze, score

@torch.inference_mode()
def run():
    io.setup();V,Q,op,log=freeze.cached('sketch');G=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();lab=gl[src];L=gl.cuda();rows=[];err=0.
    idx=src.cuda();y=lab.cuda();sources=idx.unique();tags=L[sources];gallery=G.double();P=gallery[sources]
    half=torch.as_tensor(np.load(io.OUT/'halves.npz')['half'],device='cuda')[sources]
    ap=torch.as_tensor(np.load(io.OUT/'omit.npz')['x'][:,:,:3],device='cuda')
    rng=np.random.default_rng(42);Y=Q['visual'].double();r=src.numpy();m=[np.flatnonzero(r==k) for k in sources.cpu().numpy()]
    S=torch.stack([Y[g].mean(0) for g in m]).cuda();U=Y[[rng.choice(g) for g in m]].cuda()
    T=torch.cat([P,S],1);coords=[]
    for keep in (half==0,half==1):
        pos=(torch.arange(25,device='cuda')[:,None]==tags)&keep;neg=(~pos)&keep
        def center(b):return (b.double()@T)/b.sum(1,keepdim=True)
        p,s=(center(pos)-center(neg)).chunk(2,1)
        coords.append(torch.stack([(p+s)/2,(p-s)/2,(normalize(p)+normalize(s))/2,(normalize(p)-normalize(s))/2]))
    aa,bb=coords;B=freeze.linear(torch.eye(768,device='cuda',dtype=torch.double),{k:v.double() for k,v in op.items()})
    out=[(aa*bb).sum(-1)]
    for mat in [wd.transfer(),op['proj'].double(),B]:
        C=mat.T@mat;C=C/C.diag().mean()
        out.append(((aa@C)*bb).sum(-1))
    vals=torch.stack(out).cpu().numpy()
    np.savez_compressed(io.OUT/'amplify.npz',x=vals,code=io.sha(__file__),weights=io.sha(wd.__file__),ref=io.sha(io.OUT/'paired_choice.npz'),cache=log['sha256'],gpu=torch.cuda.get_device_name())
    print(vals.mean(2),vals.sum(2)/vals[0].sum(1))
if __name__=='__main__':run()
