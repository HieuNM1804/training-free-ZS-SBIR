"""Block diagonal factorial, diagnostic only."""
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
    for i in range(0,len(q),64):
        sl=slice(i,i+64);a=mat(q[sl]);s=[];t=bl.pack(q[sl],idx,co,True)
        g=normalize(bl.signed_root(qfull[sl]).double());v=(a.double()@g[:,:,None]).squeeze(2)
        r=v-(v*g).sum(1,True)*g;h=g[:,:,None]*r[:,None,:]
        b=(a.double()-h-h.transpose(1,2)).float()
        for M,T in [(a,t),(b,b[:,idx[0],idx[1]]*co)]:
            F=torch.cat([T@z.T for z in bank.split(4096)],1)
            xx=[];yy=[]
            for z,w in zip(P.split(512),u.split(512)):
                v=M@z.T;xx.append((v*z.T).sum(1));yy.append((v*w.T).sum(1))
            G=torch.cat(xx,1);D=F-2*torch.cat(yy,1)
            if not i:
                p=P[:16];h=p[:,:,None]*u[:16,None,:]
                check=M[:4].flatten(1)@(mat(m[:16])-h-h.transpose(1,2)).flatten(1).T
                torch.testing.assert_close(D[:4,:16],check,rtol=1e-5,atol=1e-5)
            for sim in [F,D,G]:s.append(bl.score.metrics.evaluate_batch(list(zip(sim.cpu(),y[sl],strict=True)),gl,0,100))
        rows.append(torch.stack(s,1))
    x=torch.cat(rows).numpy();print(x.mean(0,dtype=float))
    np.savez_compressed(io.OUT/'paired_blocks.npz',x=x,ref=io.sha(io.OUT/'blockprobe.npz'),code=io.sha(__file__),bl=io.sha(bl.__file__),cache=[log['sha256'],plog['sha256']],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
