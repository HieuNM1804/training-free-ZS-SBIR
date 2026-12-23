"""Incompatibility of strict cross-class orders under arbitrary independent photo scales."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False)
    G=rm.embed(c['g'].cuda(),T[1],mu,False).double()
    S=torch.empty((len(Q),len(G)),device='cuda',dtype=torch.double)
    for l in range(0,len(Q),128):
        S[l:l+128]=Q[l:l+128].double()@G.T
    assert S.min()>0
    S.log_();A=S.T.contiguous()
    del G,Q
    s=torch.from_numpy(r['s']).long().cuda();g=torch.from_numpy(r['g']).long().cuda()
    y=g[s];safe=y.bincount()
    other=torch.nn.utils.rnn.pad_sequence([torch.where(y==k)[0] for k in range(25)],batch_first=True,padding_value=-1)
    weight=1./(100*s.bincount()[s].double())
    torch.testing.assert_close(torch.bincount(y,weights=weight),torch.ones(25,dtype=torch.double,device='cuda'),atol=1.e-12,rtol=0)
    den=torch.arange(1,len(g)+1,device='cuda',dtype=torch.double)
    rows=[]
    seeds=[42,43];gen=[torch.Generator(device='cuda').manual_seed(t) for t in seeds]
    n=512
    for l in range(0,len(y),64):
        sl=slice(l,l+64)
        rank=S[sl].argsort(1,descending=True);m=len(rank)
        hit=g[rank]==y[sl,None]
        neg=(~hit).cumsum(1)
        col=rank.new_zeros((m,len(g)+1))
        col.scatter_(1,neg*(~hit),rank)
        count=hit.sum(1)
        loss=(neg/den)*hit/count[:,None]
        cdf=loss.cumsum(1)
        total=loss.sum(1)
        assert (total-(1-((hit.cumsum(1)/den)*hit).sum(1)/count)).abs().max()<1e-10
        vec=[]
        for rng in gen:
            u=torch.rand((m,n),device='cuda',dtype=torch.double,generator=rng)
            v=torch.rand((m,n),device='cuda',dtype=torch.double,generator=rng)
            h=torch.searchsorted(cdf.contiguous(),cdf[:,-1:]*u,right=True).clamp(max=len(g)-1)
            i=rank.gather(1,h)
            j=col.gather(1,1+(neg.gather(1,h)*v).long())
            delta=S[sl].gather(1,j)-S[sl].gather(1,i)
            valid=total[:,None]>0
            assert ((~valid)|((g[i]==y[sl,None])&(g[j]!=y[sl,None])&(delta>=0))).all()
            z=[]
            for x,b,d in zip(i.flatten().split(4096),j.flatten().split(4096),delta.flatten().split(4096)):
                p=other[g[b]];t=p>=0
                reverse=A[b[:,None],p]-A[x[:,None],p]
                ok=(reverse>0)&t
                a=ok&(reverse<=d[:,None])&(d[:,None]>0)
                strict=a&(reverse>1e-5)&(reverse<d[:,None]-1e-5)
                w=safe[g[b]]
                prop=a.sum(1).double()/w
                even=(weight[p]*a).sum(1)
                extra=strict.sum(1).double()/w
                stats=[d==0,ok.sum(1).double()/w,prop>0,prop>.5,prop,even>.5,even,extra>0,extra>.5,extra]
                z.append(torch.stack(stats,1))
            vec.append(torch.cat(z).reshape(m,n,-1).mean(1)*total[:,None])
        rows.append(torch.cat([total[:,None],*vec],1).cpu())
        if l%2048==0:print(l,flush=True)
    X=torch.cat(rows).numpy()
    print(X.mean(0),flush=True)
    np.savez_compressed(io.OUT/'opposing_margin.npz',x=X,code=io.sha(__file__),seeds=seeds,n=n,
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
