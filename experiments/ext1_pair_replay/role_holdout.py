"""Exact conditional margins of independent drawings on errors selected by the anchor."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

def keys(scores,g,y):
    order=((scores.cpu()+1)*.5).topk(len(g),dim=1,sorted=True).indices.cuda()
    hit=g[order]==y[:,None];neg=(~hit).double()
    w=hit.double()/hit.sum(1,keepdim=True)/torch.arange(1,len(g)+1,device=y.device)
    a=w*neg.cumsum(1)-neg*w.flip(1).cumsum(1).flip(1)
    assert a.sum(1).abs().max()<1e-10
    return torch.zeros_like(a).scatter(1,order,a)

def contrasts(s):
    _,ix,n=s.unique(return_inverse=True,return_counts=True);same=ix[:,None]==ix[None,:]
    assert len(n)==100
    other=(~same).double()/n[ix][None,:]/99
    same.fill_diagonal_(False)
    peer=same.double()/(n[ix,None]-1).clamp_min(1)
    valid=n[ix]>1
    assert (other.sum(1)-1).abs().max()<1e-12 and (peer.sum(1)-valid.double()).abs().max()<1e-12
    return valid,peer,other

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False);G=rm.embed(c['g'].cuda(),T[1],mu,False)
    g=torch.as_tensor(r['g'],device='cuda',dtype=torch.long);s=torch.as_tensor(r['s'],device='cuda',dtype=torch.long);y=g[s]
    S=torch.empty(len(Q),len(G),device='cuda');A=torch.empty_like(S,dtype=torch.double)
    for l in range(0,len(Q),64):
        a=slice(l,l+64);S[a]=Q[a]@G.T;A[a]=keys(S[a],g,y[a])
    assert S.min()>0;err=[];rows=[]
    for k in range(25):
        I=torch.where(y==k)[0];valid,peer,other=contrasts(s[I]);L=S[I].double().log();Z=Q[I].double().log()
        loss=A[I].clamp_min(0).sum(1);base=(A[I]*L).sum(1)
        V=torch.cat([((A[t]/S[t]).float()@G).double()*Q[t].double() for t in I.split(64)])
        result=[loss,base]
        for H in (peer,other):
            actual=(A[I]*(H@L)).sum(1)
            frozen=(V*(H@Z-Z)).sum(1)
            delta=actual-base
            result.extend([actual,frozen,delta-frozen,loss*(actual<0)])
            b=int(torch.where(valid)[0][0]);z=int(torch.where(H[b]>0)[0][0]);ids=torch.arange(0,len(g),157,device=y.device)
            q0=Q[I[b]].double();q1=Q[I[z]].double();h=G[ids].double()
            u=h*q0;w=h*q1;u=u/u.sum(1,keepdim=True);w=w/w.sum(1,keepdim=True)
            kl=(u*(u.log()-w.log())).sum(1)
            shift=(u*(q1.log()-q0.log())).sum(1)
            torch.testing.assert_close(shift+kl,(h@q1).log()-(h@q0).log(),atol=1e-10,rtol=0)
            err.append((shift+kl-L[z,ids]+L[b,ids]).abs().max())
        data=torch.stack(result,1)[valid];assert data.isfinite().all();rows.append(data.sum(0))
        if k%5==0:print(k,flush=True)
    A=torch.stack(rows);print(A.sum(0),torch.stack(err).max(),flush=True)
    np.savez_compressed(io.OUT/'role_holdout.npz',a=A.cpu().numpy(),err=torch.stack(err).max().item(),code=io.sha(__file__),rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
