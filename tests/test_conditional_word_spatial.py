import torch

from tf_sbir import conditional_word_spatial as m


def test_conditioning_keeps_only_covariance_with_word_identity():
    rng = torch.Generator().manual_seed(62)
    q, y = [torch.randn(n, 11, dtype=torch.double, generator=rng).softmax(1) for n in (6, 7)]
    likelihood = torch.rand(7, 6, 11, dtype=torch.double, generator=rng)
    p, joint, post = m.condition(q, y, 2*likelihood)
    other = m.condition(q, y, 2-2*likelihood)[2]
    prior = q@y.T
    torch.testing.assert_close(post*p, joint)
    torch.testing.assert_close(joint+other*(1-p), prior)
    cov = ((q[None]-prior.T[:, :, None])*(likelihood-p.T[:, :, None])*y[:, None]).sum(2)
    torch.testing.assert_close((post-prior)*p, cov.T)
    torch.testing.assert_close(m.condition(q[:1], y[:1], 2*likelihood[:1, :1])[2], post[:1, :1])


def test_a_shared_spatial_map_cannot_change_the_conditional_score():
    q, y = torch.tensor([[.9, .1], [.6, .4]]), torch.tensor([[.3, .7], [.5, .5]])
    score = torch.tensor([[-.1, 2.], [1., -.3]])
    z = torch.tensor([[0., .3], [1., 2.]])[:, :, None].expand(-1, -1, 2)
    scores, p = m.scores(q, y, score, (z, z, None, None), torch.tensor([1, 0]))
    assert tuple(scores)==m.VARIANTS
    for k in ("conditional", "opposite", "outside", "wrong_word"):
        torch.testing.assert_close(scores[k], scores["own"])
    torch.testing.assert_close(scores["shared"], scores["joint"])
    torch.testing.assert_close(p, z[:, :, 0].T/2)
