"""Bounded precision attribution, Ext-1. Frozen native ranks and native scores, leave two classes out."""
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

 S=torch.empty((3,len(y),N),device='cuda');R=torch.empty_like(S,dtype=torch.int16)
 for start in range(0,len(v),64):
    sl=slice(start,start+64);V=v[sl].cuda().double();A=o['attention'][sl].cuda().double()
    Z=freeze.linear((V*A[...,None]).transpose(1,2).flatten(2),op)
    t=(Z/Z.sum(1).norm(dim=1,keepdim=True)[:,None,:]).float()
    S[:,sl]=torch.stack([o['visual'][sl].cuda()@g.T,score(t.mT@t,p),score(conditional(Z,A.mean(1)),p)])
    for a in range(3):
        top=((S[a,sl].cpu()+1)*.5).clamp(min=torch.finfo(torch.float32).eps,max=1.).topk(N,1,sorted=True).indices.cuda()
        R[a,sl]=torch.empty_like(top).scatter_(1,top,ind.expand_as(top)+1).short()
    if start%2048==0:print('score',start,flush=True)
 for T in [-R,S]:
    refs.append(torch.stack([T[:,Y==k].double().mean(1) for k in range(25)],1))
 for start in range(0,len(y),64):
    sl=slice(start,start+64);k=Y[sl];B=len(k);i=cols[k];valid=ok[k];mask=G[None,:]==k[:,None];o=[]
    def read(a):
        rank=R[a,sl].long();r=rank.gather(1,i)
        h=mask.gather(1,rank.argsort(1)).long().cumsum(1).gather(1,r-1)
        wins=((r>rank.gather(1,src[sl,None].long().cuda()))*valid).sum(1).double()/(L[k]-1)
        return r.double(),h.double(),(r-h).double(),wins
    endpoints=[read(a) for a in range(3)]
    for a in [0,1]:
      for z,T in enumerate([-R[:,sl],S[:,sl]]):
        C=refs[z][2]-refs[z][a];s0=T[a].double();s1=T[2].double()
        r0,u0,b0,w0=endpoints[a];r1,u1,b1,w1=endpoints[2]
        A=C.sum(0)-C[k];D=(A-C[G,ind])/23
        H=(A.gather(1,i)[:,None,:]-C[:,i].permute(1,0,2))/23
        def count(s,sign):
            neg=(s+sign*D)[:,cols].masked_fill(~ok[None,:,:],torch.inf).sort(2).values
            pos=(s.gather(1,i)[:,None,:]+sign*H).contiguous()
            v=L[None,:,None]-.5*(torch.searchsorted(neg,pos)+torch.searchsorted(neg,pos,right=True))
            return (v*(lab[None,:]!=k[:,None])[:,:,None]).sum(1)
        bc=count(s0,1);bi=count(s1,-1)
        if start==0:
            for h in [0,17,34]:
                alt=ind[G!=k[h]];ix=i[h,valid[h]]
                cls=torch.arange(25,device='cuda')
                use=((cls[:,None]!=k[h])&(cls[:,None]!=G[alt][None,:])).double()/23
                delta=C[:,ix].T@use-(C[:,alt]*use).sum(0)
                for s,z,target in [(s0,1,bc),(s1,-1,bi)]:
                    margin=s[h,ix,None]-s[h,None,alt]+z*delta
                    brute=(margin<0).double().sum(1)+.5*(margin==0).sum(1)
                    torch.testing.assert_close(target[h,valid[h]].double(),brute,atol=1e-10,rtol=1e-10)
        # Eight coalitions indexed by the bits C = 1, I = 2, U = 4.
        states=[]
        for u in [u0,u1]:
            for wrong in (b0,bc,bi,b1):
                den=(u+wrong).masked_fill(~valid,1.)
                states.append(((u*valid)/den).sum(1)/L[k])
        values=torch.stack(states,1)
        assert values.min()>=0 and values.max()<=1+1e-12
        torch.testing.assert_close(values[:,0],(u0/r0*valid).sum(1)/L[k],atol=1e-12,rtol=0)
        torch.testing.assert_close(values[:,7],(u1/r1*valid).sum(1)/L[k],atol=1e-12,rtol=0)
        o.append(torch.column_stack((values,w0,w1)))
    res.append(torch.stack(o,1).cpu())
    if start%2048==0:print('decomposition',start,flush=True)
 out=torch.cat(res).numpy()
 print('means',out.mean(0),flush=True)
 np.savez_compressed(io.OUT/'mass_bounded.npz',x=out,code=io.sha(__file__),source=io.sha(mass.__file__),bl=io.sha(ref_bilinear.__file__),score=io.sha(avnull.__file__),cache=meta['sha256'],gpu=torch.cuda.get_device_name(),evaluator=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
