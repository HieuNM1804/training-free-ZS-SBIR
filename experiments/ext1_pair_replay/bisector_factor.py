"""Factorial ablation PC. Only P and W enter the descriptor."""
from .mass import io,freeze,torch,np,conditional,signed_root,normalize,metric
from . import mass

def get_batch(v,o,op,sl):
    V=v[sl].cuda().double();A=o['attention'][sl].cuda().double()
    Z=freeze.linear((V*A[...,None]).transpose(1,2).flatten(2),op)
    return conditional(Z,A.mean(1)),o['visual'][sl].cuda().double()

def encode(C,f,ij,scale,check=False):
    def pack(X):return normalize(signed_root(X[:,ij[0],ij[1]])*scale)
    v=(C@f[...,None]).squeeze(-1);r=(f*v).sum(1);assert r.min()>0
    u=v/r.sqrt()[:,None]
    def outer(x):return x[...,None]*x[:,None,:]
    P=pack(outer(f));d=pack(C)-pack(outer(u));h=(P*d).sum(1)
    direction=normalize(d);coeff=(P*direction).sum(1)
    z=P-coeff[:,None]*direction
    assert z.norm(dim=1).min()>1e-9
    z=normalize(z);err=abs((z*direction).sum(1)).max()
    assert err<1e-10
    if check:
        full=lambda x:normalize(signed_root(x).flatten(1))
        full_d=normalize(full(C)-full(outer(u)));full_p=full(outer(f))
        ref=normalize(full_p-(full_d*full_p).sum(1,True)*full_d)
        torch.testing.assert_close(z@pack(C).T,ref@full(C).T,atol=1e-11,rtol=1e-11)
    W=pack(C);mid=normalize(P+W);diff=normalize(W-P)
    ref=normalize(P-diff*(P*diff).sum(1,True))
    err=torch.maximum(err,(ref-mid).abs().max());assert err<1e-10
    info=torch.stack([h,coeff,(z*mid).sum(1),(mid*P).sum(1),(W*P).sum(1)],1)
    return W.float(),info,err

@torch.inference_mode()
def run():
    io.setup();ij=torch.triu_indices(512,512,device='cuda');scale=(1+(ij[0]!=ij[1]).double()).sqrt()
    def cache(role):
        v,o,op,meta=freeze.cached(role)
        return v,o,{k:x.double() for k,x in op.items()},meta['sha256']
    v,o,op,photo=cache('photo');N=len(v);assert N==17100
    z=torch.empty((N,ij.shape[1]),device='cuda');stats=[];err=0.
    for start in range(0,N,32):
        sl=slice(start,start+32);C,f=get_batch(v,o,op,sl)
        row,h,e=encode(C,f,ij,scale,start==0)
        if start==0:torch.testing.assert_close(row[:1],encode(C[:1],f[:1],ij,scale)[0],atol=1e-7,rtol=0)
        z[sl]=row;stats.append(h.cpu());err=max(err,e.item())
        if start%4096==0:print('photo',start,err,flush=True)
    del v,o,C,f,row
    torch.cuda.empty_cache()
    v,o,op,sketch=cache('sketch');_,gl,source=io.labels();y=gl[source]
    assert len(v)==14179
    rows=[];ranks=[];ind=torch.arange(N)
    for start in range(0,len(v),64):
        sl=slice(start,start+64);C,f=get_batch(v,o,op,sl)
        q=normalize(signed_root((f[:,ij[0]]*f[:,ij[1]]).float())*scale.float())
        if start==0:
            first=conditional(freeze.linear((v[:1].cuda().double()*o['attention'][:1].cuda().double()[...,None]).transpose(1,2).flatten(2),op),o['attention'][:1].cuda().double().mean(1))
            torch.testing.assert_close(C[:1],first,rtol=1e-10,atol=1e-11)
        s=(q@z.T).cpu();rows.append(metric.evaluate.batched_metrics(s,y[sl],gl,0,100))
        order=((s+1)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1.).topk(N,1,sorted=True).indices
        ranks.append(torch.empty_like(order).scatter_(1,order,ind.expand_as(order)+1).short())
        if start%2048==0: print('query',start,flush=True)
    ap=torch.cat(rows);print('mAP and P100',ap.double().mean(0)*100,flush=True)
    del z,C,v
    R=torch.cat(ranks);votes=[]
    for k in range(25):
        mask=y==k;u,idx,n=source[mask].long().unique(sorted=True,return_inverse=True,return_counts=True)
        assert len(u)==100
        a,b=torch.triu_indices(100,100,1);rn=R[mask][:,u];c=torch.arange(len(a))
        probs=torch.zeros((100,len(a)),dtype=torch.double).index_add_(0,idx,(rn[:,a]<rn[:,b]).double())/n[:,None]
        i,j=probs[a,c],probs[b,c]
        votes.append(torch.stack([2*i-1,2*j-1,2*(probs.sum(0)-i-j)/98-1],1))
    np.savez_compressed(io.OUT/'bisector_factor.npz',ap=ap.numpy(),votes=torch.stack(votes).numpy(),stats=torch.cat(stats).numpy(),err=err,code=io.sha(__file__),source=io.sha(mass.__file__),photo=photo,sketch=sketch,gpu=torch.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))

if __name__=='__main__':run()
