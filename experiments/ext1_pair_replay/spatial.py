"""Ext-1, diagnostic only. First spatial moment of each routed message."""
import numpy as np, torch
from torch.nn.functional import normalize
from .head_pairs import io,freeze,bracket

def features(role):
    V,O,L,meta=freeze.cached(role);rr=[];L={k:z.double() for k,z in L.items()}
    xy=torch.tensor(np.indices((7,7)).reshape(2,-1)-3,dtype=torch.double,device='cuda')
    for i in range(0,len(V),128):
        sl=slice(i,i+128);v=V[sl].cuda().double();a=O['attention'][sl].cuda().double();a=a/a.sum(-1,True)
        w=xy[:,None,:]*a[:,None];mu=(a.unsqueeze(-2)@v).squeeze(-2)
        M=freeze.linear((w.unsqueeze(-2)@v[:,None]).squeeze(-2).flatten(2),L)
        B=freeze.linear((w.sum(3,True)*mu[:,None]).flatten(2),L)
        g=normalize(freeze.linear(mu.flatten(1),L));assert (g-O['visual'][sl].cuda()).abs().max()<2e-6
        T=torch.stack([M,B,M-B],1);T=T-(T@g[:,None,:,None])*g[:,None,None,:]
        assert T.flatten(2).norm(dim=2).min()>1e-10
        rr.append(normalize(T.flatten(2),dim=2).view(-1,3,2,512).float())
    f=torch.cat(rr);return O['visual'].cuda(),f,(f@f.transpose(-1,-2)).flatten(2).norm(dim=2),meta['sha256']

def axes(u,p,idx):
    f,t,r,_=u;g,h,s,_=p;z=[]
    for k in range(3):
        cross=(t[idx,k].flatten(0,1)@h[:,k].flatten(0,1).T).view(len(idx),2,len(g),2)
        z.append(cross[:,0,:,0]+cross[:,1,:,1]);z.append(cross.square().sum((1,3))/(r[idx,k,None]*s[:,k]))
    return torch.stack(z,2)

def collect(b,t):
    i,j,l,r,w,gap=b;v=t[i,j]-t[i,l]-(t[i,r]-t[i,l])*w[:,None]
    vals=torch.cat((torch.ones_like(w[:,None]),v,.5+.5*v.sign()),1);out=[]
    for eps in [.001,.0001]:
        ok=gap<=eps
        out.append(t.new_zeros((len(t),13),dtype=torch.double).index_add_(0,i[ok],vals[ok]))
    return torch.stack(out,1)

@torch.inference_mode()
def run():
    io.setup();q=features('sketch');p=features('photo');_,g,src=io.labels()
    y=g[src].cuda();g=g.cuda();src=src.cuda();picks=src.unique();stats=[];pairs=[];ctrl=[]
    for i in range(0,len(src),64):
        idx=torch.arange(i,min(i+64,len(src)),device='cuda');S=q[0][idx]@p[0].T
        z=axes(q,p,idx);same=y[idx,None]==g
        b=bracket(S,same);keep=b[1]!=src[idx][b[0]]
        stats.append(collect(tuple(v[keep] for v in b),z).cpu())
    for c in range(25):
        idx=(y==c).nonzero().flatten();ids=picks[g[picks]==c];assert len(ids)==100
        r=torch.searchsorted(ids,src[idx]);assert torch.equal(ids[r],src[idx]);n=r.bincount()[r].double()
        s=q[0][idx].double()@p[0][ids].double().T;z=axes(q,[x[ids] if torch.is_tensor(x) else x for x in p],idx)
        ctrl.append(collect(bracket(s,src[idx,None]==ids),z).cpu().sum(0))
        scores=torch.cat([s[:,:,None],z.double()],2);margin=scores[torch.arange(len(idx)),r][:,None]-scores[:,r]
        pair=margin+margin.transpose(0,1);w=(r[:,None]!=r)/(n[:,None]*n)
        assert abs(w.sum().item()-9900)<1e-6
        pairs.append((((1+pair.sign())*.5*w[:,:,None]).sum((0,1))/w.sum()).cpu())
    x=torch.cat(stats).numpy();a=torch.stack(pairs).numpy();b=torch.stack(ctrl).numpy()
    print(a.mean(0),x.sum(0),b.sum(0))
    np.savez_compressed(io.OUT/'spatial.npz',x=x,pair=a,src=b,cache=[q[-1],p[-1]],code=io.sha(__file__),ref=io.sha(io.OUT/'assignment.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
