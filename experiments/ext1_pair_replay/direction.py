"""Constant-direction diagnostic, diagnostic only."""
import numpy as np,torch
from torch.nn.functional import normalize
from . import ref_bilinear as bl
from .head_pairs import io

def mat(x):return normalize(bl.signed_root(x.transpose(1,2)@x).flatten(1)).view(-1,512,512)

@torch.inference_mode()
def run():
    io.setup();q,qfull,log=bl.messages('sketch');m,f,plog=bl.messages('photo')
    _,gl,src=io.labels();y=gl[src];P=normalize(bl.signed_root(f));vlist=[];aux=[];rows=[]
    for i in range(0,len(m),64):
        sl=slice(i,i+64);F=mat(m[sl]).double();p=normalize(P[sl].double())
        v=(F@p[:,:,None]).squeeze(-1);c=(v*p).sum(1);assert c.min()>0
        u=v-c[:,None]*p;h=p[:,:,None]*u[:,None,:];D=F-h-h.transpose(1,2)
        assert ((D@p[:,:,None]).squeeze(2)-c[:,None]*p).abs().max()<1e-9
        vlist.append(u.float());aux.append(torch.stack([c,D.flatten(1).norm(dim=1)],1))
    u=torch.cat(vlist);stats=torch.cat(aux);c,n=stats.float().T
    ck=next(io.Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt'))
    reader=io.visual.VisualReadouts(ck);last=reader.blocks[-1];v,old,op,_=bl.freeze.cached('photo')
    W=last.attn.in_proj_weight.chunk(3)[2].double().cuda();beta=last.ln_1.bias.double().cuda();op={k:t.double() for k,t in op.items()}
    B=W@beta;b=bl.freeze.linear(B,op);t=normalize(bl.signed_root(b),dim=0)
    a=old['attention'][:128].double().cuda();a=a/a.sum(-1,True);val=v[:128].double().cuda()
    err=(bl.freeze.pool(val,a,op)-bl.freeze.pool(val-B.reshape(1,12,1,64),a,op)-b).abs().max().item()
    assert err<1e-9
    p=normalize(P.double());u=u.double();z=2*(p@t)*(u@t);base=(p@t)**2
    means=[]
    for j in range(25):
        h=q[(y==j).cuda()];H=torch.zeros(512,512,dtype=torch.double,device='cuda')
        for h0 in h.split(64):H+=mat(h0).double().sum(0)
        means.append(H/len(h))
    # 2 <u, mean(X) p> for every sketch class and photo
    ctrl=torch.stack([2*((p@M)*u).sum(1) for M in means])
    print(err,b.norm().item(),z.mean().item(),ctrl.mean().item())
    np.savez_compressed(io.OUT/'direction.npz',z=z.cpu().numpy(),base=base.cpu().numpy(),ctrl=ctrl.cpu().numpy(),err=err,norm=b.norm().item(),ref=io.sha(io.OUT/'hub.npz'),code=io.sha(__file__),bl=io.sha(bl.__file__),cache=[log['sha256'],plog['sha256']],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
