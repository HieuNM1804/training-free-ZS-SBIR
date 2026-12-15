"""Synthetic controls for the side-specific spatial observation."""

import torch
from torch.nn import functional as F

from tf_sbir import spatial_evidence_crossover as testable


def toy(n, seed, h=7):
    rng = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)
    return dict(law=rand(n, 7, h).softmax(-1), detail=F.normalize(rand(n, 5), dim=1),
                basis=torch.linalg.qr(rand(n, 5, 3)).Q, profile_p=F.normalize(rand(n, 3, h), dim=1))


def test_likelihood_ratio_has_the_right_sign():
    p = torch.tensor([.7, .1, .2], dtype=torch.float64)
    y = torch.tensor([.1, .1, .8], dtype=torch.float64)
    c = torch.tensor([.2, .1, .6], dtype=torch.float64)
    update_sketch = ((p*c)/(p@c))@y
    update_photo = p@((y*c)/(y@c))
    r = testable.ratio(p, y, c)
    assert r>0
    torch.testing.assert_close(r, (update_sketch/update_photo).log())
    torch.testing.assert_close(r, -testable.ratio(y, p, c))


def test_matrix_matches_independent_pairs_and_map_reversal():
    q, g = toy(3, 5), toy(4, 6)
    perm = torch.arange(6, -1, -1)
    out = testable.diagnostics(q, g, perm)
    for a in range(3):
        for b in range(4):
            p, y = q["law"][a, -1], g["law"][b, 3]
            fwd = q["detail"][a]@g["basis"][b]@g["profile_p"][b]
            rev = g["detail"][b]@q["basis"][a]@q["profile_p"][a]
            c, d = [.5+v.asin()/torch.pi for v in (fwd, rev)]
            r = ((y@c)/(p@c)).log()
            s = ((y@d)/(p@d)).log()
            torch.testing.assert_close(out["ratio"][a, b], r)
            torch.testing.assert_close(out["reverse"][a, b], s)
            torch.testing.assert_close(out["difference"][a, b], r-s)
            torch.testing.assert_close(out["shuffle"][a, b], ((y@c[perm])/(p@c[perm])).log())


def test_uniform_observation_and_source_groups():
    laws = toy(4, 2)["law"]
    z = testable.response(laws, torch.full((4, 7), .5))
    torch.testing.assert_close(z[:, :, 0], 1-laws.square().sum(2))
    torch.testing.assert_close(z[:, :, 1], torch.zeros_like(z[:, :, 1]))
    v = torch.tensor([[.1,.1,.2,.9],[.1,.3,.2,.4]])
    diag = testable.compare(v, torch.tensor([0, 1]), torch.tensor([0, 0]),
                            torch.tensor([0,0,0,1]), torch.tensor([True,True,False,False]))
    expected = torch.tensor([[.1,.15,.25,.1,.5,.2,0.],[.3,.15,1.,.1,1.,.2,1.]])
    torch.testing.assert_close(diag, expected)


def test_swapped_spectra_or_order_without_sorting_the_maps():
    from tf_sbir import spatial_rank_exchange as exchange
    q, g = toy(3, 12), toy(4, 56)
    p = exchange.views({**q, "locked":6})
    y = exchange.views({**g, "locked":3})
    out = exchange.table(q, g, p, y)
    assert set(out)==set(exchange.KEYS)
    for a in range(3):
        for b in range(4):
            coord = q["detail"][a]@g["basis"][b]
            cosine = coord@g["profile_p"][b]
            c = .5+cosine.asin()/torch.pi
            for suffix, i, j in (("",6,3), ("_native",1,1)):
                rows = {"p":q["law"][a,i], "y":g["law"][b,j]}
                for rank, u in rows.items():
                    for mass, v in rows.items():
                        indices = u.argsort(descending=True, stable=True)
                        expected = c[indices]@v.sort(descending=True).values
                        torch.testing.assert_close(out[rank+mass+suffix][a,b], expected)
            torch.testing.assert_close(out["linear"][a,b], cosine@g["law"][b,3])
            assert abs(out["direction"][a,b])<=out["radius"][a,b]+1e-8


def test_zero_detail_and_interaction_decomposition():
    from tf_sbir import spatial_projection_parts as geom
    rng = torch.Generator().manual_seed(123)
    x = torch.randn(8,49,3,generator=rng,dtype=torch.float64)
    b = torch.linalg.qr(x-x.mean(1,keepdim=True)).Q
    v = torch.randn(8,49,generator=rng,dtype=torch.float64)
    v = F.normalize(v-v.mean(1,keepdim=True),dim=1)
    mean, delta, pair = geom.parts(b)
    estimate = mean+(delta*v.square()).sum(1)+(v*(pair@v[:,:,None])[:,:,0]).sum(1)
    direct = (v[:,None]@b).square().sum((1,2))
    torch.testing.assert_close(estimate,direct)
    torch.testing.assert_close(pair.sum(1),torch.zeros_like(v))
    torch.testing.assert_close(pair.diagonal(dim1=1,dim2=2),torch.zeros_like(v))
    sketch = geom.encode(v.float(),b.float())
    gallery = geom.encode(torch.zeros_like(v[:2].float()),b[:2].float())
    table = geom.scores(sketch,gallery,torch.arange(49),geom.rings("cpu"))
    assert not table["texture"].any() and not table["reverse"].any()
    torch.testing.assert_close(table["energy"],table["wrong"])


def test_analytic_ring_expectation_including_singletons():
    from itertools import permutations
    from tf_sbir import spatial_projection_parts as geom
    ring = F.one_hot(torch.tensor([0,0,1,1,1,2])).double()
    x = torch.tensor([[1.,2.,-3.,.25,0.,-.25]],dtype=torch.float64)
    y = torch.cat([x[:,[*a,*b,5]] for a in permutations(range(2)) for b in permutations(range(2,5))])
    expected = (y.T@y)/len(y)
    torch.testing.assert_close(geom.radial(x,ring)[0],expected)
