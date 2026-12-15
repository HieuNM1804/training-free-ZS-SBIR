import torch
from torch.nn import functional as F

from tf_sbir import word_spatial_agreement as m


def fixture():
    rng = torch.Generator().manual_seed(42)
    a, b = F.normalize(torch.randn(2, 6, 24, generator=rng), dim=-1)
    d = torch.randn(6, 8, 24, generator=rng)
    delta = torch.cat((d, (b-a-d.sum(1))[:, None, :]), 1)
    words = F.normalize(torch.randn(17, 24, generator=rng))
    s = F.normalize(torch.randn(4, 9, generator=rng))
    return a, b, delta, words, s


def test_factors_reproduce_dense_projection_for_each_photo():
    a, b, delta, words, s = fixture()
    views = m.projected(a, b, delta, words, True)
    basis, z = views["basis"], views["profile"]
    dense = F.normalize(basis@(basis.transpose(1, 2)@views["outside"]), dim=1)
    torch.testing.assert_close(basis@z, dense, atol=2e-5, rtol=1e-4)
    score, full, mag, chord = m.spatial(s, views)
    torch.testing.assert_close(score, m.agreement(s@dense), atol=2e-5, rtol=1e-4)
    assert score.shape==full.shape==(6, 4, 17) and mag.shape==chord.shape==(4, 6)
    for i in range(len(a)):
        single = m.projected(a[i:i+1], b[i:i+1], delta[i:i+1], words, True)
        one = m.spatial(s[:1], single)[0]
        torch.testing.assert_close(one, score[i:i+1, :1], atol=2e-5, rtol=1e-4)


def test_agreement_is_joint_probability_relative_to_a_fair_bit():
    a, b, delta, words, s = fixture()
    views = m.projected(a, b, delta, words, True)
    codes = m.spatial(s, views)
    p, y = (100*(b[:4]@words.T)).softmax(-1), (b@words.T).softmax(-1)
    base = s@views["advance"].T
    z = m.scores(p, y, base, codes, torch.arange(17))
    torch.testing.assert_close(z["wrong_word"], z["profile"])
    for i in range(len(p)):
        for j in range(len(y)):
            dot = (s[i]@views["basis"][j])@views["profile"][j]
            prob = 1-dot.clamp(-1, 1).acos()/torch.pi
            target = 2*base[i, j]*sum(p[i, k]*y[j, k]*prob[k] for k in range(17))
            torch.testing.assert_close(target, z["profile"][i, j])
    torch.testing.assert_close(m.agreement(torch.tensor([-1., 0., 1.])), torch.tensor([0., 1., 2.]))


def test_no_spatial_evidence_is_neutral():
    a, b, delta, words, s = fixture()
    views = m.projected(a, b, delta, words, True)
    neutral = m.spatial(s*0, views)
    for value in neutral:
        assert torch.equal(value, torch.ones_like(value))
