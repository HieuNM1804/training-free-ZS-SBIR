import torch

from tf_sbir.word_disagreement import intervene
from tf_sbir.visual_word_choice import reference


def test_all_tie_and_discord_types_with_duplicated_references():
    torch.manual_seed(42)
    y = torch.randn(5, 4, dtype=torch.double).softmax(1)
    y[4] = y[0]
    p = torch.randn(3, 4, dtype=torch.double).softmax(1)
    v = torch.tensor([[0, 1, 2, 3, 0], [1, 2, 1, 2, 1], [0, 1, 2, 3, 0]])
    t = torch.stack((v[0], -v[1], v[2]*0))
    out, _, energy, err = intervene(p, y, v, t)
    assert err.max() < 1e-12
    def win(x):
        a = x[:, :, None]-x[:, None, :]
        return (a>0).double()+.5*(a==0)
    b = reference(y)
    joint = p[:, :, None]*b.T
    pair = .5*(1+win(v)-win(t))
    expected = 2*torch.einsum("bwi,bij,bj->bw", joint, pair, joint.sum(1))
    torch.testing.assert_close(expected.float(), out["discord"])
    torch.testing.assert_close(out["discord"][0], p[0].float())
    torch.testing.assert_close(out["discord"][1], out["visual"][1])
    assert (energy[:, 7:, 0] <= energy[:, 1:2, 0]+1e-10).all()
    torch.testing.assert_close(out["discord"], intervene(p, y, t, v)[0]["reverse"])


def test_disagreement_is_inductive_and_independent_of_monotonic_score_transforms():
    torch.manual_seed(42)
    y = torch.randn(31, 13).softmax(1)
    q = torch.randn(5, 13).softmax(1)
    v, t = torch.randn(2, 5, 31)
    out = intervene(q, y, v, t)[0]
    torch.testing.assert_close(out["discord"][:1], intervene(q[:1], y, v[:1].exp(), 8*t[:1])[0]["discord"])


def test_permutation_null_exact_with_ties_and_lexical_identity():
    from itertools import permutations
    from tf_sbir.word_preference_null import tables, align

    torch.manual_seed(42)
    y = torch.randn(4, 5, dtype=torch.double).softmax(1)
    p = torch.randn(3, 5, dtype=torch.double).softmax(1)
    v, t = torch.randn(2, 3, 4)
    v[:, 0] = v[:, 2]
    q, z, x = tables(p, y, v, t)
    got = torch.stack([tables(p, y, v[:, list(order)], t)[-1][:, -1]
                       for order in permutations(range(4))]).mean(0)
    torch.testing.assert_close(x[:, 2], got)
    target = torch.tensor([[True, False, False, True], [True, False, True, True], [False, True, False, False]])
    stats, distance, err = align(q, y, z, x, target)
    assert err.max() < 1e-10 and (distance >= 0).all() and (distance <= 1.).all()
    torch.testing.assert_close(stats[:, 1, 0]+stats[:, 2, 0], stats[:, 3, 0])
    torch.testing.assert_close(stats[:, :, 0], stats[:, :, 3]+stats[:, :, 4])


def test_ap_decomposition_ties_empty_hits_and_moving_prefix():
    from tf_sbir.word_rank_effect import positions, split

    gallery = torch.tensor([0, 0, 0, 1, 1, 1])
    labels = torch.tensor([0, 0, 1, 1])
    before = torch.tensor([[.9,.8,.5,.7,.3,.2], [.3,.2,.1,.9,.8,.7],
                           [.9,.8,.5,.7,.6,.3], [.1,.2,.3,.4,.5,.6]])
    after = before.flip(1)
    for k in (0, 3):
        left, right = [positions(x, labels, gallery, k, 3) for x in (before, after)]
        factors, endpoints = split(left, right, torch.full((4,), 3), k)
        torch.testing.assert_close(sum(factors[:3]), endpoints[1]-endpoints[0])
        backward = split(right, left, torch.full((4,), 3), k)[0]
        for n in range(5):
            torch.testing.assert_close(factors[n], -backward[n])
        if k:
            assert endpoints[0][1] == 0 and endpoints[1][1] == 1.
            assert (factors[2].abs()>0).any()
            assert (factors[4]-factors[3]).abs().max() > .05
        else:
            assert (factors[1]==0).all() and (factors[2]==0).all()
            torch.testing.assert_close(factors[4], factors[3])
    tied = positions(torch.ones_like(before), labels, gallery, 3, 3)
    assert split(tied, tied, torch.full((4,), 3), 3)[0][3].abs().max() == 0.
