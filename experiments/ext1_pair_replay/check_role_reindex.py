"""Check the head reindexing control with ties, fixed-center and nonsymmetric cases."""
import torch as t
from .role_reindex import assignment


def test():
    g=t.Generator().manual_seed(429)
    t.set_num_threads(1)
    grid=t.arange(49)
    points=[tuple(sorted((abs(i//7-3),abs(i%7-3)))) for i in range(49)]
    orbits=[t.tensor([i for i,p in enumerate(points) if p==cell]) for cell in sorted(set(points))]
    assert len(orbits)==10
    for n in (1,11,12):
        for a in [t.rand(3,n,49,dtype=t.double,generator=g),
                  t.randint(0,4,(3,n,49),generator=g).double(), t.ones(3,n,49,dtype=t.double)]:
            v=t.randn(3,n,49,5,dtype=t.double,generator=g)
            for shell in (True,False):
                perm=assignment(a,shell)
                assert (perm.sort(2).values==grid).all()
                if shell:
                    assert (perm[:,:,24]==24).all()
                for loc in (orbits if shell else [grid]):
                    expected=loc[t.argsort(a[:,:,loc],dim=2,descending=True,stable=True)]
                    assert t.equal(perm[:,:,loc],expected)
                before=a[...,None]*v
                after=before.gather(2,perm[...,None].expand_as(before))
                t.testing.assert_close(before.sum(2),after.sum(2),rtol=0,atol=1e-11)
    print('18 reindexing controls, stable ties, center, 10 position orbits and head means OK')


if __name__=='__main__':
    test()
