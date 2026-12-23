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
    S[:,sl]=torch.stack([(normalize(u.float())@g.T).square(),(normalize(signed_root(u.float()))@p.T).square()])
    vs=[]
    for a in range(2):
        vs.append(metric.evaluate.batched_metrics(S[a,sl].cpu(),y[sl],gl,0,100))
        top=((S[a,sl].cpu()+1)*.5).clamp(min=torch.finfo(torch.float32).eps,max=1.).topk(N,1,sorted=True).indices.cuda()
        R[a,sl]=torch.empty_like(top).scatter_(1,top,ind.expand_as(top)+1).short()
    res.append(torch.stack(vs,1))
    if start%2048==0:print('score',start,flush=True)

 del B,C,v,V,A,Z
 torch.cuda.empty_cache()
 out=[];sizes=[];sources=src.long().cuda()
 def win(x):return (x>0).double()+.5*(x==0)
 for k in range(25):
    z=torch.where(Y==k)[0];i=sources[z];u,idx,n=i.unique(return_inverse=True,return_counts=True)
    m=(i[:,None]!=i[None,:]);weight=m.double()/n[idx,None]/n[idx][None,:]
    assert abs(weight.sum().item()-len(u)*(len(u)-1))<1e-8
    sizes.append([len(z),len(u),m.sum().item()//2]);modes=[]
    for mode,T in enumerate((S,R)):
        x=T[:,z[:,None],i[None,:]].double()
        if mode: x.neg_()
        a=x.diagonal(dim1=1,dim2=2)[:,:,None]-x
        b=a.mT;v=torch.stack([win(a+b),win(a),win(a)*win(b),(a+b==0).double()],1)
        modes.append((v*weight).sum((2,3))/weight.sum())
    out.append(torch.stack(modes).cpu())
 np.savez_compressed(io.OUT/'mass_schur.npz',x=torch.stack(out).numpy(),err=err,ap=torch.cat(res).numpy(),sizes=sizes,code=io.sha(__file__),source=io.sha(mass.__file__),bl=io.sha(ref_bilinear.__file__),score=io.sha(avnull.__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
