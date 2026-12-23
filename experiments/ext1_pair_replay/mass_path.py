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

 S=torch.empty((6,len(y),N),device='cuda');R=torch.empty_like(S,dtype=torch.int16)
 for start in range(0,len(v),64):
    sl=slice(start,start+64);V=v[sl].cuda().double();A=o['attention'][sl].cuda().double()
    Z=freeze.linear((V*A[...,None]).transpose(1,2).flatten(2),op)
    f=o['visual'][sl].cuda();h=normalize(signed_root(f));direct=f@g.T;root=h@p.T
    C=conditional(Z,A.mean(1));K=normalize(C.float().flatten(1)).reshape(-1,512,512)
    raw=torch.cat([((K@chunk.T)*chunk.T).sum(1) for chunk in g.split(1024)],1)
    if start==0:
        L=f[:,:,None]*f[:,None,:];T=normalize(signed_root(L).flatten(1)).reshape(-1,512,512)
        torch.testing.assert_close(T,h[:,:,None]*h[:,None,:],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(((T@p[:100].T)*p[:100].T).sum(1),root[:,:100].square(),rtol=1e-5,atol=1e-6)
    S[:,sl]=torch.stack([direct,root,root.square(),direct.square(),raw,score(C,p)])
    vs=[]
    for a in range(6):
        vs.append(metric.evaluate.batched_metrics(S[a,sl].cpu(),y[sl],gl,0,100))
        top=((S[a,sl].cpu()+1)*.5).clamp(min=torch.finfo(torch.float32).eps,max=1.).topk(N,1,sorted=True).indices.cuda()
        R[a,sl]=torch.empty_like(top).scatter_(1,top,ind.expand_as(top)+1).short()
    res.append(torch.stack(vs,1))
    if start%2048==0:print('score',start,flush=True)

 del K,C,v,V,A,Z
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
 np.savez_compressed(io.OUT/'mass_path.npz',x=torch.stack(out).numpy(),ap=torch.cat(res).numpy(),sizes=sizes,code=io.sha(__file__),source=io.sha(mass.__file__),bl=io.sha(ref_bilinear.__file__),score=io.sha(avnull.__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
