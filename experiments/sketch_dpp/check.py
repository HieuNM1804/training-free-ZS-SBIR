from itertools import combinations
import torch as t
from diverse import MODES, marginal, blocks

t.manual_seed(42)
t.set_num_threads(2)
w = t.nn.functional.normalize(t.randn(13, 6))
w[1] = w[0]
p = t.randn(9, 13).softmax(1)
p[0] = 1e-15
p[0, 0] = 1
g = t.randn(15, 13).softmax(1)
for mode in MODES:
    out = marginal(p, w, mode, tile=4)
    z = w[t.randperm(len(w), generator=t.Generator().manual_seed(42))] if mode == 'shuffled' else w
    ref = t.zeros_like(p, dtype=t.double)
    for i,j in combinations(range(13), 2):
        det = 1 if mode == 'id_only' else max(0,1-float(z[i] @ z[j])**2)
        pair = p[:, i].double()*p[:, j]*det
        ref[:, i] += pair
        ref[:, j] += pair
    ref = p if mode == 'Z' else (ref/ref.sum(1,keepdim=True)).float()
    t.testing.assert_close(out, ref, atol=2e-6, rtol=0)
    t.testing.assert_close(out[:1], marginal(p[:1], w, mode, tile=7), atol=2e-6, rtol=0)
    scores = list(blocks(out,g,batch=4))
    assert [i for i,_ in scores] == [0,4,8]
    t.testing.assert_close(t.cat([s for _,s in scores]),ref@g.T)
    print(mode, 'max error',float((out-ref).abs().max()))
