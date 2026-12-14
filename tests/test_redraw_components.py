import itertools

import torch
from torch.nn.functional import normalize

from tf_sbir.redraw_components import contributions


def test_exact_different_drawings_and_signed_partial_terms():
    rng = torch.Generator().manual_seed(42)
    src = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4])
    labels = torch.tensor([0, 0, 1, 1, 1])
    q = normalize(torch.randn(len(src), 7, generator=rng, dtype=torch.double))
    g = normalize(torch.randn(5, 7, generator=rng, dtype=torch.double))
    x = torch.randn(q.shape, generator=rng, dtype=torch.double)
    y = torch.randn(g.shape, generator=rng, dtype=torch.double)
    parts = {"a": (x, y), "b": (q-x, g-y)}
    out, size, eligible = contributions(q, g, src, labels, parts)
    assert int(eligible.sum()) == 10 and not eligible[-1]
    torch.testing.assert_close((out["a"]+out["b"])[..., :-1], out["total"][..., :-1])
    for tag, (qx, gy) in (("a", (x, y)), ("total", (q, g))):
        shift = (qx[eligible]-gy[src[eligible]]).mean(0)
        for group, across in itertools.product(range(2), range(2)):
            examples = []
            for r, s in itertools.product(range(10), repeat=2):
                i, j = src[r], src[s]
                if i == j or labels[i] != group or int(labels[i] != labels[j]) != across:
                    continue
                dif = g[i] - g[j]
                m = (q[r]-q[s]) @ dif / 2
                d = (q[r]+q[s]) @ dif / 2
                ml = (qx[r]-qx[s]) @ dif / 2
                dl = (qx[r]+qx[s]-gy[i]-gy[j]) @ dif / 2
                r2 = torch.where((src == i) & (torch.arange(len(src)) != r))[0]
                s2 = torch.where((src == j) & (torch.arange(len(src)) != s))[0]
                repeats = []
                for h, k in itertools.product(r2, s2):
                    m2 = (q[h]-q[k]) @ dif / 2
                    d2 = (q[h]+q[k]) @ dif / 2
                    repeats.append(torch.stack([ml, ml*m, ml*m2, dl*d, dl*d2, ml*(m-m2),
                                                d*(shift @ dif), (shift @ dif).square()]))
                examples.append(torch.stack(repeats).mean(0))
            assert len(examples) == int(size[group, across])
            torch.testing.assert_close(out[tag][group, across], torch.stack(examples).mean(0))
