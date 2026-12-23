"""Verify which pathway changes. A direct-only linear test makes both effects exact."""
from .role_b1penult import t,four


def test():
    t.set_num_threads(1)
    class Attn(t.nn.Module):
        def forward(self,z):
            return z+z.mean(0,keepdim=True),None
    class Block(t.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attn()
            self.ln_2 = t.nn.Identity()
            self.mlp = t.nn.Identity()
        def forward(self,x):
            u = x+self.attn(x)[0]
            return u+self.mlp(self.ln_2(u))
    z = t.randn((7,12,4),generator=t.Generator().manual_seed(42),dtype=t.double)
    a,b = Block(),Block()
    (s00,s01,s10,s11),(u,v) = four(z,a,b)
    t.testing.assert_close(s11,b(a(z))[0])
    t.testing.assert_close(s10-s00,2*(v-u))
    t.testing.assert_close(s01-s00,2*(v-u)*(1+1/len(z)))
    t.testing.assert_close(s00+s11,s01+s10)
    assert not b.attn._forward_hooks and not a.ln_2._forward_pre_hooks
    print('Penultimate paths checked independently and hooks removed')


if __name__=='__main__':
    test()
