"""Classwise attribution for false matches, diagnostic only."""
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
    idx=torch.triu_indices(512,512,device='cuda');co=(1+(idx[0]!=idx[1]).float()).sqrt()
    torch.cuda.empty_cache();bank=bl.bank(m,idx,co,True)
    out=torch.empty(3,len(q),len(m),device='cpu');lens=[]
    for i in range(0,len(q),64):
        sl=slice(i,i+64);a=mat(q[sl]);s=[];t=bl.pack(q[sl],idx,co,True)
        g=normalize(bl.signed_root(qfull[sl]).double());v=(a.double()@g[:,:,None]).squeeze(2)
        r=v-(v*g).sum(1,True)*g;h=g[:,:,None]*r[:,None,:]
        b=(a.double()-h-h.transpose(1,2)).float()
        lens.append(b.flatten(1).norm(dim=1).cpu())
        F=torch.cat([t@z.T for z in bank.split(4096)],1)
        uv=torch.cat([((a@z.T)*w.T).sum(1) for z,w in zip(P.split(512),u.split(512))],1)
        out[0,sl]=F.cpu();out[1,sl]=((F-2*uv)/n).cpu()
        out[2,sl]=torch.cat([((a@z.T)*z.T).sum(1) for z in P.split(512)],1).cpu()
    byclass=[];ap=[]
    for t in out:
        parts=[]
        for i in range(0,len(q),128):
            sl=slice(i,i+128);s=((t[sl]+1)*.5).clamp(min=torch.finfo(t.dtype).eps,max=1.)
            order=s.topk(len(gl),dim=1).indices
            pos=(gl[order]==y[sl,None]).double()
            z=pos/(pos.sum(1,True)*torch.arange(1,len(gl)+1))
            cost=(1-pos)*z.flip(1).cumsum(1).flip(1)
            parts.append(torch.zeros_like(cost).scatter_(1,order,cost))
        scores=torch.cat(parts);ap.append(1-scores.sum(1))
        byclass.append(torch.stack([scores[y==l].mean(0) for l in range(25)]))
    ap=torch.stack(ap,1).numpy();ref=np.load(io.OUT/'blockprobe.npz')['x'][:,[0,2,4],0]
    print(ap.mean(0),abs(ap-ref).max(),flush=True)
    np.savez_compressed(io.OUT/'hub.npz',cost=torch.stack(byclass).numpy(),ap=ap,ref=io.sha(io.OUT/'blockprobe.npz'),code=io.sha(__file__),bl=io.sha(bl.__file__),cache=[log['sha256'],plog['sha256']],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
