"""Source-specific prediction in the full native single-word vocabulary."""
from .radial import io,torch,np
from . import native_ties as nt,opposite_text as ot

def test(x,T,probe,targets):
    out=[];err=0.
    A,B=T
    unit=torch.nn.functional.normalize(T.double(),dim=-1)
    for l in range(0,len(x),128):
        sl=slice(l,l+128)
        L=(100*(x[sl]@A.T)).double()
        p=L.softmax(1)
        z,rank=L.sort(descending=True,stable=True)
        den=z[:,:-2]-z[:,2:]
        w=torch.where(den>0,(z[:,1:-1]-z[:,2:])/den,.5)
        def resid(s):return ot.between(s.gather(1,rank),w)
        signals=[]
        for U in unit:
            q=((p@U)@U.T-p)/(1-p)
            if l==0:
                i=p[0].argmax()
                mix=p[0].clone();mix[i]=0;mix/=mix.sum()
                err=max(err,float((q[0,i]-mix@(U@U[i])).abs()))
            signals.append(resid(q).sign())
        m=p.gather(1,rank[:,1:-1])
        # All validation uses held-out labels after both text measures.
        rows=[]
        for t in targets:
            r=resid(100*((probe[sl].double()-t[sl])@B.double().T))
            rows.extend([(m*r*s).sum(1) for s in signals])
        rows.append(m.sum(1))
        out.append(torch.stack(rows,1).cpu())
        if l%4096==0:print(l,err,flush=True)
    assert err<1.e-8
    return torch.cat(out).numpy(),err

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    T=c['N'].cuda()
    g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
    y=g[s];ids=s.unique();assert len(ids)==2500
    Q=c['q'].cuda();G=c['g'].cuda()
    def targets(img,lab):
        sums=img.new_zeros(25,512,dtype=torch.double).index_add_(0,lab,img.double())
        n=torch.bincount(lab)[:,None]
        return sums,n,(sums.sum(0)-sums)/(len(img)-n)
    sg,ng,og=targets(G,g);sq,nq,oq=targets(Q,y)
    src=Q.new_zeros(len(g),512,dtype=torch.double).index_add_(0,s,Q.double())[ids]
    count=torch.bincount(s,minlength=len(g))[ids,None]
    cats=g[ids]
    qs,ns,_=targets(src/count,cats);gs,ms,_=targets(G[ids],cats)
    assert ns.eq(100).all() and ms.eq(100).all()
    q,e=test(Q,T,G[s],[og[y],(sg[y]-G[s])/(ng[y]-1),(gs[y]-G[s])/99])
    z,f=test(G[ids],T.flip(0),src/count,[oq[cats],(sq[cats]-src)/(nq[cats]-count),(qs[cats]-src/count)/99])
    for name,t in [('sketch',q),('photo',z)]:
        print(name,(t[:,:6]/t[:,6:7]).mean(0),flush=True)
    np.savez_compressed(io.OUT/'native_prediction.npz',q=q,g=z,err=[e,f],code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),
        ot=io.sha(ot.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
