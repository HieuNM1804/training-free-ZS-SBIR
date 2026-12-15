import torch
from torch.nn import functional as F

from tf_sbir import name_concentration_terms as terms
from tf_sbir.local_agreement_retrieval import local_agreement


def test_centered_components_reconstruct_the_existing_local_read():
    torch.manual_seed(42)
    u, ref = [F.normalize(torch.randn(5, 96)) for _ in range(2)]
    words = F.normalize(torch.randn(31, 96))
    prior = torch.randn(5, 31).softmax(1)
    values = torch.randn(5, 7, 96)
    mass = torch.randn(5, 7).softmax(1)
    total = torch.rand(5, 1)
    z, parts = terms.components(u, words, mass, total, values, ref, prior)
    p, sd, delta = terms.arms(z, parts)
    torch.testing.assert_close(p[15], local_agreement(u, ref, prior, mass, total, values, words),
                               rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(F.normalize(p[0].sqrt(), p=1), p[1])
    torch.testing.assert_close(sd[:, 1], sd[:, 0]/2)
    torch.testing.assert_close(delta.sum(1), sd[:, 15]-sd[:, 0])


def test_repeated_local_vectors_uniform_prior_no_shift():
    torch.manual_seed(42)
    u = F.normalize(torch.randn(4, 64, dtype=torch.double))
    words = F.normalize(torch.randn(39, 64, dtype=torch.double))
    prior = torch.ones(4, 39, dtype=torch.double)/39
    values = torch.randn(4, 1, 64, dtype=torch.double).expand(-1, 3, -1)
    mass = torch.ones(4, 3, dtype=torch.double)/3
    z, parts = terms.components(u, words, mass, mass[:, :1], values, u, prior)
    torch.testing.assert_close(parts[1:], torch.zeros_like(parts[1:]))
    p, _, _ = terms.arms(z, parts)
    torch.testing.assert_close(p[-1], p[1])
