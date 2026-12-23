"""Check the reference-only rank statistic by explicit weighted comparisons."""
from .role_rivalorder import t, preference, flip, diagnostic, divide, rs


def test():
    t.set_num_threads(1)
    cl = t.arange(4).repeat_interleave(4)
    ip = t.arange(len(cl))
    inv = ip.repeat_interleave(1+ip%3)
    g = t.Generator().manual_seed(42)
    s,y = [divide(cl,i) for i in (42,43)]
    panels = t.stack([s,1-s,y,1-y])
    values = []
    for ref in (ip,inv):
        scores = t.randint(0,4,(len(inv),len(ref)),generator=g).double()
        obs = preference(scores,inv,ref,cl,panels)
        for i,part in enumerate(panels):
            for j,q in enumerate(inv):
                mass = part[ref].double()*(cl[ref]!=cl[q])/ref.bincount()[ref]
                row = t.zeros(4,dtype=t.double)
                compare = scores[j][:,None]-scores[j]
                wins = ((1+compare.sign())/2)@mass/mass.sum()
                row.scatter_add_(0,cl[ref],wins*mass/2)
                t.testing.assert_close(obs[i,j],row)
        truth = scores.clone()
        truth[cl[inv][:,None]==cl[ref]] += 10
        t.testing.assert_close(preference(truth**2,inv,ref,cl,panels),obs)
        loss,_ = rs.losses(scores,inv,ref,cl,panels)
        values.append(t.stack([loss,obs]))
    a,b = values
    assert (flip(a[0,0],3*a[0,0],cl[inv])==0).all()
    u = t.tensor([[0.,2.,5.,5.]],dtype=t.double)
    v = t.tensor([[0.,7.,2.,3.]],dtype=t.double)
    expected = t.tensor([[0.,0.,0.,1.,1.,0.]],dtype=t.double)
    t.testing.assert_close(flip(u,v,cl[:1]),expected)
    t.testing.assert_close(flip(v,u,cl[:1]),-expected)
    assert diagnostic(a,a,inv,cl).abs().max()==0
    stats = diagnostic(a,b,inv,cl)
    t.testing.assert_close(stats,diagnostic(b,a,inv,cl))
    t.testing.assert_close(stats,diagnostic(3*a,5*b,inv,cl))
    assert (stats[:,:2,:,4]<=1).all()
    print('Negative-only CDF, strict reversals, ties, symmetry, positive scaling OK')


if __name__=='__main__':
    test()
