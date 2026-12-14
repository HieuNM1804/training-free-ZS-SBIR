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
