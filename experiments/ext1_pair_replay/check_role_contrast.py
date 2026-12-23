"""CLS attention role separation is orthogonal and independent of the value origin."""
from .role_contrast import parts,t


def test():
    t.set_num_threads(1)
    gen = t.Generator().manual_seed(42)
    rnd = lambda *s:t.randn(s,dtype=t.double,generator=gen)
    for n,h in [(1,1),(7,4),(49,12)]:
        b = rnd(5,h,n,1).sigmoid()
        b[0] = 0
        b[1] = 1
        logits = rnd(5,h,n,n)
        c,v = rnd(5,h,1,8),rnd(5,h,n,8)
        u = logits.softmax(-1)@v
        x,y = parts(b,c,u)
        def zero(z):
            t.testing.assert_close(z,t.zeros_like(z),rtol=0,atol=1.e-10)
        zero(x+y+u-(b*c+(1-b)*u))
        zero((b*y).sum(2))
        zero((x*y).sum((2,3)))
        zero(x[0])
        zero(y[0])
        zero(parts(b,c,u[:,:,:1].expand_as(u))[1])
        w = rnd(5,h,1,8)
        a,d = parts(b,c+w,u+w)
        zero(a-x)
        zero(d-y)
        # Residual error cannot decrease by choosing another constant direction.
        torch_error = ((y-b*w).square()-y.square()).sum((2,3))
        zero(torch_error-(b*w).square().sum((2,3)))
        perm = t.randperm(n,generator=gen)
        p,q = parts(b[:,:,perm],c,u[:,:,perm])
        zero(p-x[:,:,perm])
        zero(q-y[:,:,perm])
    print('CLS broadcast/contraction identity, orthogonality, minimizer and origin invariance OK')


if __name__=='__main__':
    test()
