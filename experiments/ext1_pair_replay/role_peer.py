"""Redraw of the same source against a class-controlled redraw, no feature is shared at retrieval."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,route_symmetric as rs,role_exchange as ex

def table(c,T,mu,r):
    N,G=len(c['q']),len(c['g'])
    X=torch.empty((7,N,G),device='cuda')
    meta=io.OUT/'route_symmetric.npz';prior=np.load(meta)
    V={}
    for k in ('q','g'):
        loc=io.META/('symmetric_'+k+'.pt');assert prior[k+'file']==io.sha(loc)
        u=torch.load(loc,map_location='cpu',mmap=True,weights_only=True)
        V[k]=[c[k].contiguous().cuda()]+[u[:,i].contiguous().cuda() for i in (1,2,3)]
    for i in [1,2,3,0]:
        Q=rm.embed(V['q'][i],T[0],mu,False);H=rm.embed(V['g'][i],T[1],mu,False)
        for j in range(0,N,64):X[i,j:j+64]=Q[j:j+64]@H.T
        del Q
        if i:del H
    for i in (4,5,6):
        Q=rm.embed(V['q'][0],T[1],mu,False) if i==4 else (rm.embed(V['g'][0],T[0],mu,False) if i==5 else H)
        s=torch.from_numpy(r['s']).long().cuda()
        for j in range(0,N,64):
            a=Q[j:j+64] if i==4 else Q[s[j:j+64]]
            X[i,j:j+64]=a@H.T
        del Q
    assert all(b.isfinite().all() for u in X for b in u.split(128))
    return X

def sample(X,g,s,seed,n):
    y=g[s];N=len(s);G=len(g)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    def rand(k):return torch.rand((k,n),device='cuda',generator=gen,dtype=torch.double)
    ids,inv,cnt=torch.unique(s,return_inverse=True,return_counts=True)
    starts=cnt.cumsum(0)-cnt;flat=inv.argsort(stable=True)
    byclass=ids[g[ids].argsort(stable=True)].reshape(25,100)
    assert torch.equal(g[byclass],torch.arange(25,device='cuda')[:,None].expand(25,100))
    rid=torch.zeros(G,device='cuda',dtype=torch.long);rid[ids]=flat[starts]
    freq=torch.bincount(s,minlength=G)
    den=torch.arange(1,G+1,device='cuda',dtype=torch.double)
    X0=X[0].T.contiguous()
    out=[]
    for k in range(25):
        q_all=torch.where(y==k)[0]
        sources=byclass[k];rep=rid[sources]
        sq=s[q_all]
        weight=1./freq[sq].double()
        assert abs(float(weight.sum())-100)<1e-9
        results=[]
        for q in q_all.split(32):
            m=len(q)
            order=X[0,q].argsort(dim=1,descending=True,stable=True)
            yes=(g[order]==k);neg=(~yes).cumsum(1)
            col=order.new_zeros((m,G+1))
            col.scatter_(1,neg*(~yes),order)
            loss=(neg/den)*yes/yes.sum(1)[:,None]
            cdf=loss.cumsum(1);total=loss.sum(1)
            h=torch.searchsorted(cdf.contiguous(),cdf[:,-1:]*rand(m),right=True).clamp(max=G-1)
            p=order.gather(1,h);b=col.gather(1,1+(neg.gather(1,h)*rand(m)).long())
            a=X[:,q[:,None],p];v=X[:,q[:,None],b]
            assert ((total[:,None]==0)|((g[p]==k)&(g[b]!=k)&(a[0]<=v[0]))).all()
            ok=(p!=s[q,None])&(freq[s[q,None]]>1)
            persistent=(v[:4]>a[:4]).all(0)&ok
            pair=persistent&(v[4]>=a[4])&(a[5]>v[5])&(a[6]>v[6])
            fail=persistent&(v[4]>=a[4])&(a[5]<=v[5])&(a[6]<=v[6])
            groups=torch.stack([persistent,pair,fail,ok&~persistent],2)
            other=(k+1+(24*rand(m)).long())%25
            src=byclass[other,(100*rand(m)).long()]
            first=(freq.cumsum(0)-freq)[src]
            peer=flat[first+(rand(m)*freq[src]).long()]
            assert torch.equal(s[peer],src)
            outside=X[0,peer,p]>X[0,peer,b]
            qc=q[:,None].expand_as(p).reshape(-1)
            values=[]
            for A,B,C in zip(qc.split(2048),p.flatten().split(2048),b.flatten().split(2048)):
                same=(s[A,None]==sq)&(A[:,None]!=q_all)
                diff=(s[A,None]!=sq)&(B[:,None]!=sq)
                wins=X0[B[:,None],q_all]>X0[C[:,None],q_all]
                redraw=(wins&same).sum(1).double()/same.sum(1).clamp_min(1)
                count=((B[:,None]!=sources)&(s[A,None]!=sources))
                assert count.sum(1).min()>=98
                alt=((wins&diff)*weight).sum(1)/count.sum(1)
                photo=((X[5,rep,B[:,None]]>X[5,rep,C[:,None]])&count).sum(1).double()/count.sum(1)
                if len(values)==0:
                    torch.testing.assert_close((diff*weight).sum(1),count.sum(1).double(),atol=1e-10,rtol=0)
                values.append(torch.stack([redraw,alt,photo],1))
            same,others,photo=torch.cat(values).view(m,n,3).unbind(2)
            vals=torch.stack([torch.ones_like(same),same,others,photo,outside.double(),
                (same-others),photo-others,(same>.5).double(),(others>.5).double()],2)
            weighted=(groups.double().transpose(1,2)@vals)/n
            results.append((weighted*total[:,None,None]).sum(0))
        out.append(torch.stack(results).sum(0))
        if k%5==0:print(seed,k,out[-1][0,:4],flush=True)
    return torch.stack(out).cpu().numpy()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    r,c=nt.cached();T,mu=rm.bank(c)
    old=io.OUT/'role_exchange.npz';prior=np.load(old)
    assert prior['code']==io.sha(ex.__file__) and prior['sym']==io.sha(io.OUT/'route_symmetric.npz')
    X=table(c,T,mu,r);g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
    n=1024;seeds=[42,43]
    out=np.stack([sample(X,g,s,i,n) for i in seeds])
    print(out.sum(1)*100/len(s),flush=True)
    np.savez_compressed(io.OUT/'role_peer.npz',x=out,code=io.sha(__file__),seeds=seeds,n=n,
        nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),prior=io.sha(old),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
