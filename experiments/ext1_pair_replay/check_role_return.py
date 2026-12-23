"""Direct blocked-edge and position-control tests with synthetic transformer blocks."""
from itertools import permutations
from .role_return import t,edges,cls,contact


@t.inference_mode()
def test():
    t.set_num_threads(1)
    random = t.Generator().manual_seed(42)
    with t.random.fork_rng(devices=[]):
        t.manual_seed(42)
        class Example(t.nn.Module):
            def __init__(self):
                super().__init__()
                self.ln_1 = t.nn.LayerNorm(16)
                self.attn = t.nn.MultiheadAttention(16,4)
                self.ln_2 = t.nn.LayerNorm(16)
                self.mlp = t.nn.Sequential(t.nn.Linear(16,32),t.nn.GELU(),t.nn.Linear(32,16))

            def forward(self,z,mask=None):
                x = self.ln_1(z)
                u = z+self.attn(x,x,x,need_weights=False,attn_mask=mask)[0]
                return u+self.mlp(self.ln_2(u))

        blocks = [Example().double().eval() for _ in range(3)]
    z = t.randn((5,3,16),generator=random,dtype=t.double)
    mask = t.zeros((5,5),dtype=t.bool)
    mask[1:,0] = True
    for layer in blocks:
        x = layer.ln_1(z)
        b,r = edges(layer,x)
        full = layer.attn(x,x,x,need_weights=True)[1]
        t.testing.assert_close(b,full[:,1:,0])
        t.testing.assert_close(r,full[:,0,1:])
        m = contact(b,r)
        pairs = t.stack([(r*b[:,list(ix)]).sum(1) for ix in permutations(range(4))])
        t.testing.assert_close(m[:,1],pairs.mean(0))
        t.testing.assert_close(cls(layer,z[:1],x),layer(z)[:1])
        out = layer(z,mask)
        t.testing.assert_close(out[:1],layer(z)[:1])
        t.testing.assert_close(out[1:],layer(z[1:]))
        z = layer(z)
    print('CLS read, permutation mean and patch-only mask match dense block evaluation')


if __name__=='__main__':
    test()
