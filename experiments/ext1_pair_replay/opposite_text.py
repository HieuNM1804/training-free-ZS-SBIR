"""Local interpolation at fixed text logits. No label-conditioned retrieval."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

def between(z,w):
    return z[:,1:-1]-w*z[:,:-2]-(1-w)*z[:,2:]

def test(x,T,mu,probe,other,same):
    out=[];err=0.
    A,B=T
    unit=torch.nn.functional.normalize(T.double(),dim=-1)
    for l in range(0,len(x),128):
        sl=slice(l,l+128)
        L=(100*(x[sl]@A.T)).double()
        p=(L+mu.log().double()).softmax(1)
        coh=[]
        for U in unit:
            S=(p@U)@U.T
            q=(S-p)/(1-p)
            if l==0:
                i=p[0].argmax()
                w=p[0].clone();w[i]=0;w/=w.sum()
                err=max(err,float((q[0,i]-w@(U@U[i])).abs()))
            coh.append(q)
        # Validation outcomes, never a part of a score.
        actual=100*(probe[sl].double()@B.double().T)
        D=[actual-100*(z[sl].double()@B.double().T) for z in (other,same)]
        parts=[]
        for sub in (slice(None,601),slice(601,None)):
            z,rank=L[:,sub].sort(descending=True,stable=True)
            denom=z[:,:-2]-z[:,2:]
            w=torch.where(denom>0,(z[:,1:-1]-z[:,2:])/denom,.5)
            assert w.min()>=0 and w.max()<=1.
            def resid(u):return between(u[:,sub].gather(1,rank),w)
            u,v=[resid(c).sign() for c in coh]
            m=p[:,sub].gather(1,rank[:,1:-1])
            rows=[]
            for target in D:
                r=resid(target)
                rows.extend([(m*r*g).sum(1) for g in (u,v)])
            rows.extend([m.sum(1),(m*(u!=v)).sum(1)])
            parts.append(torch.stack(rows,1))
        out.append(torch.stack(parts,1).cpu())
        if l%4096==0: print(l,err,flush=True)
    assert err<1.e-8
    return torch.cat(out).numpy(),err

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    T,mu=rm.bank(c)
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
    q,e=test(Q,T,mu,G[s],og[y],(sg[y]-G[s])/(ng[y]-1))
    z,f=test(G[ids],T.flip(0),mu,src/count,oq[cats],(sq[cats]-src)/(nq[cats]-count))
    for name,arr in [('sketch',q),('photo',z)]:
        t=arr.sum(1)
        print(name,(t[:,:4]/t[:,4:5]).mean(0),flush=True)
    np.savez_compressed(io.OUT/'opposite_text.npz',q=q,g=z,err=[e,f],code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),
        rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
