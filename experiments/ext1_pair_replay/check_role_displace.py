"""Exact checks for displacement, no-motion, and the collapsed destination control."""
from .role_displace import np,t,transfer,messages,freeze,radial


def test():
    t.set_num_threads(1)
    gen = t.Generator().manual_seed(42)
    rand = lambda *s:t.randn(*s,dtype=t.double,generator=gen)
    for n,h in [(2,1),(7,4),(49,12)]:
        b,c,j = 4,4,7
        dim = h*c
        op = dict(out=rand(dim,dim),gain=rand(dim),proj=rand(dim,j))
        a = rand(b,h,n).softmax(-1)
        a[0]=1/n
        a[1]=0.
        a[1,:,0]=1.
        v = rand(b,h,n,c)
        z = t.minimum(a,t.full_like(a,1/n))
        for kind in ('maximal','independent'):
            T = transfer(a,kind)
            if kind=='maximal':
                t.testing.assert_close(T.diagonal(dim1=-2,dim2=-1),t.zeros_like(a))
                T += t.diag_embed(z)
                t.testing.assert_close(T.diagonal(dim1=-2,dim2=-1).sum(-1),1-.5*(a-1/n).abs().sum(-1))
            t.testing.assert_close(T.sum(-1),a)
            t.testing.assert_close(T.sum(-2),t.full_like(a,1/n))
            f,g,_ = messages(v,a,op,kind)
            t.testing.assert_close(f.sum(1),g)
            t.testing.assert_close(f,messages(v+rand(b,h,1,c),a,op,kind)[0])
            i = t.randperm(n,generator=gen)
            t.testing.assert_close(radial(f),radial(messages(v[:,:,i],a[:,:,i],op,kind)[0]))
            constant = v[:,:,:1].expand_as(v)
            t.testing.assert_close(messages(constant,a,op,kind)[0],t.zeros_like(f))
            if kind=='independent':
                d = ((v-v.mean(2,keepdim=True))*a[...,None]).transpose(1,2).flatten(2)
                t.testing.assert_close(f.reshape(b,n,n,j).sum(2),freeze.linear(d,op))
            else:
                t.testing.assert_close(f[0],t.zeros_like(f[0]))
    print('Displacement: optimal diagonal, marginal conservation, translation, indexing, D and zero cases OK')


if __name__ == '__main__':
    test()
