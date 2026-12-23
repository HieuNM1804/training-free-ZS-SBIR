"""Verify the conditional state against exact enumeration on a toy model."""
from itertools import product
from .role_latentcls import conditional_states, t

def test():
    t.set_num_threads(1)
    t.manual_seed(42)
    B,H,I,C,D = 3,3,4,2,5
    def x(*shape):
        return t.randn(*shape,dtype=t.double)
    a = x(B,H,I).softmax(2)
    v = x(B,H,I,C)
    W = x(D,H*C)
    base = x(B,D)
    state = base + ((a.unsqueeze(2)@v).flatten(1))@W.T
    p,out = conditional_states(state,a,v,W)
    num = t.zeros_like(out)
    den = t.zeros_like(p)
    for choices in product(range(I),repeat=H):
        mask = t.tensor(choices)
        value = base+v[:,t.arange(H),mask].flatten(1)@W.T
        w = a[:,t.arange(H),mask].prod(1)/H
        for i in choices:
            den[:,i] += w
            num[:,i] += value*w[:,None]
    t.testing.assert_close(den,p,rtol=0,atol=1e-13)
    t.testing.assert_close(num/p[...,None],out,rtol=0,atol=1e-13)
    t.testing.assert_close((p[:,None]@out).squeeze(1),state,rtol=0,atol=1e-13)
    # Change the origin of every head, keeping the mean state fixed.
    u = x(B,H,1,C)
    q,z = conditional_states(state,a,v+u,W)
    t.testing.assert_close(z,out,rtol=0,atol=1e-13)
    t.testing.assert_close(conditional_states(state,a,u.expand_as(v),W)[1],
                           state[:,None].expand_as(out),rtol=0,atol=1e-13)
    print('conditional states, means, head offsets and constants OK')

if __name__=='__main__':
    test()
