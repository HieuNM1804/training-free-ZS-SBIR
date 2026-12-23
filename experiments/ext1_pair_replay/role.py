"""Row/column factorial, diagnostic only."""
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
        dt=b[:,idx[0],idx[1]]*co
        out[0,sl]=F.cpu();out[1,sl]=(F-2*uv).cpu()
        out[2,sl]=torch.cat([dt@z.T for z in bank.split(4096)],1).cpu()
    nq=torch.cat(lens);np_=n.cpu();assert min(nq.min(),np_.min())>0
    def ev(t,left,right,scale=None):
        obs=[]
        for i in range(0,len(left),256):
            sl=slice(i,i+256);v=t[sl].contiguous()
            if scale is not None:v=v/scale
            obs.append(bl.score.metrics.evaluate_batch(list(zip(v,left[sl],strict=True)),right,0,100))
        return torch.cat(obs)
    row=torch.stack([ev(t,y,gl) for t in out]+[ev(out[1],y,gl,np_)],1)
    col=torch.stack([ev(t.T,gl,y) for t in out]+[ev(out[2].T,gl,y,nq)],1)
    print(row.double().mean(0),col.double().mean(0))
    np.savez_compressed(io.OUT/'role.npz',row=row.numpy(),col=col.numpy(),gl=gl.numpy(),y=y.numpy(),nq=nq.numpy(),np_=np_.numpy(),ref=io.sha(io.OUT/'paired_blocks.npz'),code=io.sha(__file__),bl=io.sha(bl.__file__),cache=[log['sha256'],plog['sha256']],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
