"""Synthetic oracles for the closed-form readout. Never draws benchmark features."""
from .role_jointhead import joint, moment, variability, torch as t


def test():
    t.set_num_threads(1)
    g = t.Generator().manual_seed(4291)
    def sample(*shape):
        return t.randn(*shape, generator=g, dtype=t.float64)
    def close(x,y):
        t.testing.assert_close(x,y,atol=2e-10,rtol=2e-9)

    for h,n in [(2,2),(3,7),(5,11),(12,49)]:
        a=(sample(3,h,n)*2).softmax(-1)
        x,y=a[:,0],a[:,1]
        prob=joint(x,y)
        close(prob.sum(-1),x)
        close(prob.sum(-2),y)
        close(prob,joint(y,x).mT)
        close(joint(x,x),x.diag_embed())
        if n==2:
            close(prob.diagonal(dim1=-1,dim2=-2), t.minimum(x,y))
        v=sample(3,h,n,9)
        idx=t.randperm(n,generator=g)
        M,err=moment(v,a,True,True)
        assert err < 1e-10 and t.linalg.eigvalsh(M).min() > -1e-10
        close(moment(v[:,:,idx],a[:,:,idx],True)[0],M)
        close(moment(v.flip(1),a.flip(1),True)[0],M)
        close(moment(v,a[:,:1].expand_as(a),True)[0],
              v.sum(1).mT@(v.sum(1)*x[:,:,None]))
        c=v[:,:,:1].expand_as(v)
        close(moment(c,a,True)[0],c[:,:,:1].sum(1).mT@c[:,:,:1].sum(1))
        close(moment(c,a,False)[0],moment(c,a,True)[0])
        assert (variability(c,a)[:,1]>0).all()
        # Proportional split of a single location should leave the law unchanged.
        vw=t.cat([v,v[:,:,:1]],2)
        aw=t.cat([a,a[:,:,:1]*.7],2)
        aw[:,:,0]*=.3
        close(moment(vw,aw,True)[0],M)
    print('marginals, symmetry, binary, PSD, permutations, constant, duplicate OK')
    # A direct Monte Carlo check on a fixed toy problem, separate from retrieval.
    a=sample(4,6).softmax(-1)
    v=sample(4,6,3)
    E=t.empty(300000,1,6,dtype=t.float64).exponential_(generator=g)
    for coupled in [True,False]:
        if not coupled:
            E=t.empty(300000,4,6,dtype=t.float64).exponential_(generator=g)
        I=(E/a).argmin(-1)
        Y=v[t.arange(4),I].sum(1)
        x=Y[:,:,None]*Y[:,None,:]
        expected=moment(v[None],a[None],coupled,True)[0][0]
        z=(x.mean(0)-expected).abs()/(x.std(0)/len(x)**.5)
        assert z.max()<5.5
        print('Monte Carlo SE',coupled,round(float(z.max()),4))


if __name__=='__main__':
    test()
