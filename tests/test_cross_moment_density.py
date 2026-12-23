import unittest

import torch
from torch.distributions import MultivariateNormal, kl_divergence

from experiments.depiction_cross_moments import gaussian


class CrossMomentDensityTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(42)
        x, y = (torch.randn(4, 8, gaussian.DIM, generator=rng) / 6 for _ in range(2))
        fields = {"mean_uu": x.transpose(1, 2) @ x, "mean_vv": y.transpose(1, 2) @ y,
                  "mean_cross": x.transpose(1, 2) @ y, "mean_shuffled": x.transpose(1, 2) @ y.roll(3, 1)}
        self.codes = gaussian.codes(fields, "mean", True)

    def test_direction_matches_photo_to_sketch_gaussian_kl(self):
        cov, inv, logdet = self.codes["joint"]
        actual = gaussian.divergence(inv, logdet, cov, logdet)
        matrices = cov.reshape(len(cov), 2 * gaussian.DIM, 2 * gaussian.DIM).double()
        gaussians = [MultivariateNormal(torch.zeros(2 * gaussian.DIM, dtype=torch.float64), covariance_matrix=m)
                     for m in matrices]
        expected = torch.stack([torch.stack([kl_divergence(photo, sketch) for photo in gaussians]) for sketch in gaussians])
        torch.testing.assert_close(actual.double(), expected, atol=8e-6, rtol=1e-5)

    def test_sign_flip_preserves_marginals_and_determinants(self):
        for key in ("joint", "correlation"):
            cov, _, logdet = self.codes[key]
            alt, _, alt_ld = self.codes["flipped_" + key]
            dim = gaussian.DIM
            a, b = (v.reshape(len(v), 2 * dim, 2 * dim) for v in (cov, alt))
            torch.testing.assert_close(a[:, :dim, :dim], b[:, :dim, :dim])
            torch.testing.assert_close(a[:, dim:, dim:], b[:, dim:, dim:])
            torch.testing.assert_close(a[:, dim:, :dim], -b[:, dim:, :dim])
            torch.testing.assert_close(logdet, alt_ld)
