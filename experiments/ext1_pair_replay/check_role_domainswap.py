"""Synthetic, hand-verifiable threshold cases and the matched linear identity."""
from .role_domainswap import t, measure, summarize, geometry


def test():
    t.set_num_threads(1)
    gen = t.Generator().manual_seed(42)
    cl = t.arange(3).repeat_interleave(3)
    ip = t.arange(len(cl))
    inv = t.repeat_interleave(ip,t.tensor([1,3,4,1,2,3,2,3,2]))
    n = len(inv)
    s = t.ones(n,n,dtype=t.double)
    a,e = measure(s,inv,inv,cl)
    assert e<1.e-10
    t.testing.assert_close(a,t.tensor([[.25,0.]],dtype=t.double).expand(n,2))
    perfect = (cl[inv][:,None]==cl[inv]).double()
    a,e = measure(perfect,inv,inv,cl)
    t.testing.assert_close(a,t.ones_like(a))
    # Two positives, one tied negative in the first threshold, five further negatives.
    ex = t.tensor([[9,1,1,1,0,0,0,0,0]],dtype=t.double)
    a,e = measure(ex,ip[:1],ip,cl)
    t.testing.assert_close(a,t.tensor([[2/3,5/6]],dtype=t.double))
    b,_ = measure(ex[:,inv],ip[:1],inv,cl)
    t.testing.assert_close(a,b)
    z = t.randperm(n,generator=gen)
    c,_ = measure(ex[:,inv[z]],ip[:1],inv[z],cl)
    t.testing.assert_close(a,c)
    q,p = [t.randn(k,12,dtype=t.double,generator=gen) for k in [n,len(ip)]]
    views = [(q,inv),(p,ip)]
    ss,sp,ps,pp = [summarize(l@r.T,u,v,cl,'cpu')[0] for l,u in views for r,v in views]
    pred = geometry(q,p,inv,cl,'cpu')
    t.testing.assert_close(pred,((ss-sp-ps+pp)/2)[:,1])
    shift = t.randn(12,dtype=t.double,generator=gen)
    # A global translation cancels in the balanced macro average only.
    t.testing.assert_close(pred.mean(),geometry(q+shift,p,inv,cl,'cpu').mean())
    t.testing.assert_close(geometry(p[ip],p,ip,cl,'cpu'),t.zeros_like(pred))
    print('Matched domains, thresholds, weighting, source masks and linear contrast OK')


if __name__=='__main__':
    test()
