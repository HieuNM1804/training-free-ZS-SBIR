"""Ext-1 diagnostic. Paired redraws in one class, independent descriptors."""
from .mass import torch,np,io,freeze,normalize,conditional,score,signed_root,metric
from . import mass,ref_bilinear,avnull

@torch.inference_mode()
def run():
 io.setup();v,o,op,meta=freeze.cached('sketch');op={k:t.double() for k,t in op.items()}
 g=freeze.source('photo')[0]['visual'].cuda();p=normalize(signed_root(g))
 _,gl,src=io.labels();y=gl[src];G=gl.long().cuda();res=[]
 refs=[];N=len(G);ind=torch.arange(N,device='cuda');lab=torch.arange(25,device='cuda');Y=y.long().cuda()
 L=torch.bincount(G);width=int(L.max());cols=ind[None,:].expand(25,-1).masked_fill(G[None,:]!=lab[:,None],N).topk(width,1,largest=False).values
 ok=cols<N;cols=cols.clamp_max(N-1)

 err=0.;S=torch.empty((2,len(y),N),device='cuda');R=torch.empty_like(S,dtype=torch.int16)
 for start in range(0,len(v),64):
    sl=slice(start,start+64);V=v[sl].cuda().double();A=o['attention'][sl].cuda().double()
    Z=freeze.linear((V*A[...,None]).transpose(1,2).flatten(2),op)
    f=o['visual'][sl].cuda().double();C=conditional(Z,A.mean(1))
    t=(C@f[...,None]).squeeze(-1);den=(t*f).sum(1);assert den.min()>0
    u=t/den.sqrt()[:,None];B=u[:,:,None]*u[:,None,:]
    err=max(err,(((C-B)@f[...,None]).flatten(1).norm(dim=1)/t.norm(dim=1)).max().item())
    assert err<1e-10
    if start==0:
        ref=score(B,p)
        torch.testing.assert_close(ref,(normalize(signed_root(u.float()))@p.T).square(),rtol=1e-5,atol=1e-6)
        e=torch.linalg.eigvalsh((C-B)[:2]);assert e.min()>-1e-10*e.max()
    S[:,sl]=torch.stack([(normalize(signed_root(u.float()))@p.T).square(),score(C,p)])
    vs=[]
    for a in range(2):
        vs.append(metric.evaluate.batched_metrics(S[a,sl].cpu(),y[sl],gl,0,100))
        top=((S[a,sl].cpu()+1)*.5).clamp(min=torch.finfo(torch.float32).eps,max=1.).topk(N,1,sorted=True).indices.cuda()
        R[a,sl]=torch.empty_like(top).scatter_(1,top,ind.expand_as(top)+1).short()
    res.append(torch.stack(vs,1))
    if start%2048==0:print('score',start,flush=True)

 del B,C,v,V,A,Z
 torch.cuda.empty_cache()

 out=[];tables=[];sources=src.long().cuda();del S
 for k in range(25):
    z=torch.where(Y==k)[0];i=sources[z];u,idx,n=i.unique(return_inverse=True,return_counts=True)
    assert len(u)==100
    aa,bb=torch.triu_indices(len(u),len(u),1,device='cuda');cnt=len(aa)
    pref=R[:,:,u];near=[];away=[];orig=[]
    for r in pref:
        rk=r[z];s=rk[:,aa]<rk[:,bb]
        probs=torch.zeros(100,cnt,device='cuda',dtype=torch.double).index_add_(0,idx,s.double())/n[:,None]
        # For each pair, +1 votes for the first photo and -1 for the second.
        col=torch.arange(cnt,device='cuda');own1=probs[aa,col]*2-1;own2=probs[bb,col]*2-1
        mask=torch.ones_like(probs,dtype=torch.bool);mask[aa,col]=False;mask[bb,col]=False
        same=probs.T[mask.T].reshape(cnt,98).T*2-1
        other=[]
        for l in range(25):
            if l==k: continue
            t=r[Y==l];other.append((t[:,aa]<t[:,bb]).double().mean(0)*2-1)
        def stats(votes):
            n=len(votes);su=votes.sum(0)
            U=(su.square()-votes.square().sum(0))/(n*(n-1))
            ids=torch.triu_indices(n,n,1,device='cuda')
            small=votes[:,[0,cnt//2,-1]]
            expected=(small[ids[0]]*small[ids[1]]).mean(0)
            torch.testing.assert_close(U[[0,cnt//2,-1]],expected,atol=1e-12,rtol=0)
            return [U,votes.mean(0)*(own1+own2)*.5]
        v=torch.stack([own1*own2,*stats(same),*stats(torch.stack(other))])
        orig.append(((1+v)*.5).T.cpu())
    out.append(torch.stack(orig))
 np.savez_compressed(io.OUT/'mass_agree.npz',x=torch.stack(out).numpy(),ap=torch.cat(res).numpy(),code=io.sha(__file__),source=io.sha(mass.__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
