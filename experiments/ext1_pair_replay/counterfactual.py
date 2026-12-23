"""Counterfactual diagnosis only, diagnostic only."""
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
    out=torch.empty(2,len(q),len(m),device='cpu');lens=[]
    for i in range(0,len(q),64):
        sl=slice(i,i+64);a=mat(q[sl]);s=[];t=bl.pack(q[sl],idx,co,True)
        g=normalize(bl.signed_root(qfull[sl]).double());v=(a.double()@g[:,:,None]).squeeze(2)
        r=v-(v*g).sum(1,True)*g;h=g[:,:,None]*r[:,None,:]
        b=(a.double()-h-h.transpose(1,2)).float()
        lens.append(b.flatten(1).norm(dim=1).cpu())
        F=torch.cat([t@z.T for z in bank.split(4096)],1)
        uv=torch.cat([((a@z.T)*w.T).sum(1) for z,w in zip(P.split(512),u.split(512))],1)
        out[0,sl]=F.cpu();out[1,sl]=((F-2*uv)/n).cpu()
    ref=io.OUT/'hub.npz';cost=np.load(ref)['cost'];groups=np.zeros((2,25,len(gl)),np.int8)
    rng=np.random.default_rng(42);ties=np.random.default_rng(42)
    for a in range(25):
        groups[:,a,gl.numpy()==a]=4
        for b in range(25):
            if a==b:continue
            other=(np.arange(25)!=a)&(np.arange(25)!=b);I=np.where(gl.numpy()==b)[0]
            A=cost[0][:,I];B=A-cost[1][:,I];h=A[other].mean(0);j=B[other].mean(0)
            perm=rng.permutation(len(h));idx=perm[np.argsort(h[perm],kind='stable')]
            groups[:,a,I]=2
            for k,bins in enumerate([[idx],np.array_split(idx,10)]):
                for ind in bins:
                    t=ties.permutation(ind);chosen=t[np.argsort(-j[t],kind='stable')[:round(len(t)/10)]]
                    groups[k,a,I[chosen]]=1
    assert groups.min()==1
    ap=torch.empty((len(y),2,8),dtype=torch.double)
    for i in range(0,len(y),128):
        sl=slice(i,i+128);x,z=out[:,sl];a=y[sl]
        for k,m in enumerate(torch.from_numpy(groups[:,a.numpy()])):
            for r in range(8):
                if k==1 and r in (0,3,4,7):ap[sl,k,r]=ap[sl,0,r];continue
                v=torch.where((m&r)!=0,z,x)
                order=((v+1)*.5).clamp(min=torch.finfo(v.dtype).eps,max=1.).topk(len(gl),dim=1).indices
                hit=(gl[order]==a[:,None]).double()
                ap[sl,k,r]=(hit*hit.cumsum(1)/torch.arange(1,len(gl)+1)).sum(1)/hit.sum(1)
    print(ap.mean(0));np.savez_compressed(io.OUT/'counterfactual.npz',ap=ap.numpy(),groups=groups,ref=io.sha(ref),code=io.sha(__file__),bl=io.sha(bl.__file__),cache=[log['sha256'],plog['sha256']],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
