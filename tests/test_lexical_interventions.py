import unittest

import torch
from torch.nn import functional as F

from experiments.lexical_rank_calibration.head_interchange import pooled, states
from experiments.lexical_rank_calibration.intervention import exchange
from tf_sbir import distinct_b1_witness as witness, noun_response_transport as transport, shared_noun_races as race


class LexicalInterventionTests(unittest.TestCase):
    def test_rank_swaps_keep_the_declared_probability_or_the_declared_order(self):
        a = torch.tensor([[.55, .30, .15], [.2, .7, .1]])
        b = torch.tensor([[.1, .25, .65], [.8, .05, .15]])
        variants, rank = exchange(a, b)
        torch.testing.assert_close(variants["identity"].sort().values, a.sort().values)
        torch.testing.assert_close(variants["identity"].argmax(1), b.argmax(1))
        torch.testing.assert_close(variants["confidence"].argmax(1), a.argmax(1))
        torch.testing.assert_close(variants["confidence"].sort().values, b.sort().values)
        torch.testing.assert_close(rank, torch.tensor([3, 2]))

    def test_identical_reference_quantiles_replay_ties_and_extrapolate(self):
        reference = torch.tensor([[0., 1., 1., 2., 4.], [2., 2., 3., 5., 8.]])
        source = torch.tensor([[-1., 0.], [1., 2.], [6., 11.]])
        actual = transport.transfer(source, reference, 2 * reference + 4, "quantile")
        torch.testing.assert_close(actual, 2 * source + 4)

    def test_shared_event_probability_for_identical_readings(self):
        self.assertLess(race.verify(), 1e-12)
        p = torch.tensor([[.2, .3, .5]], dtype=torch.float64)
        support = torch.full_like(p, .6)
        terms = race.ordered_terms(p, p[:, None, :], support, support[:, None, :])
        torch.testing.assert_close(race.shared(terms, "unit"), torch.ones(1, 1, dtype=p.dtype))
        torch.testing.assert_close(race.shared(terms, "diffuse"), torch.full((1, 1), .6 / 1.4, dtype=p.dtype))

    def test_sparse_and_dense_b1_exclusion_match_explicit_per_word_queries(self):
        rng = torch.Generator().manual_seed(42)
        atoms = torch.randn(11, 7, generator=rng)
        logits = torch.randn(3, 11, generator=rng).double()
        lex = torch.rand(3, 11, generator=rng).softmax(1)
        gp = torch.rand(4, 11, generator=rng).softmax(1)
        gh = F.normalize(torch.randn(4, 7, generator=rng))
        for k in (3, 11):
            rep = witness.components(logits, k, 1.5, atoms)
            for mode in ("independent", "omit", "orthogonal"):
                with self.subTest(k=k, mode=mode):
                    score = witness.lexical_text(lex, gp, gh, gh @ atoms.T, rep, mode)
                    reference = witness.explicit(lex, gp, gh, atoms, rep, mode)
                    torch.testing.assert_close(score, reference, atol=2e-6, rtol=1e-5)

    def test_reusing_own_head_components_reproduces_the_original_message(self):
        rng = torch.Generator().manual_seed(42)
        a = torch.rand(3, 12, 49, generator=rng)
        a = .7 * a / a.sum(2, keepdim=True)
        v = torch.randn(3, 12, 49, 64, generator=rng)
        expected = pooled(a, v)
        for name, x in states(a, v, a, v, expected.norm(dim=2)):
            if name != "position_shifted":
                with self.subTest(name=name):
                    torch.testing.assert_close(x, expected, atol=2e-6, rtol=1e-5)
