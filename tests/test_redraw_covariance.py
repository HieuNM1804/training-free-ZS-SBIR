import unittest

import torch

from tf_sbir import redraw_noise


class RedrawCovarianceTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(42)
        self.hu = torch.randn(2, 5, 7, generator=rng, dtype=torch.float64)
        self.hv = torch.randn(2, 5, 4, generator=rng, dtype=torch.float64)
        self.u = torch.randn(2, 7, generator=rng, dtype=torch.float64)
        self.v = torch.randn(2, 4, generator=rng, dtype=torch.float64)

    def full_covariance(self, sign):
        h = torch.cat((self.hu, sign * self.hv), dim=2)
        return torch.eye(11, dtype=h.dtype) + h.transpose(1, 2) @ h

    def test_low_rank_posterior_equals_dense_linear_system(self):
        for mode, sign in (("shared", 1), ("flipped", -1)):
            a, b = redraw_noise.condition(self.u, self.v, self.hu, self.hv, mode)
            y = torch.cat((self.u, self.v), dim=1)[:, :, None]
            expected = torch.linalg.solve(self.full_covariance(sign), y)
            torch.testing.assert_close(torch.cat((a, b), dim=1), expected[:, :, 0])

    def test_sign_control_matches_the_full_gaussian_log_density_ratio(self):
        y = torch.cat((self.u, self.v), dim=1)[:, :, None]
        def density(sign):
            cov = self.full_covariance(sign)
            quad = y.transpose(1, 2) @ torch.linalg.solve(cov, y)
            return -.5 * (quad.flatten() + torch.linalg.slogdet(cov).logabsdet)
        result = redraw_noise.cross_sign_gain(self.u[:, :, None], self.v[:, :, None], self.hu, self.hv)
        torch.testing.assert_close(result[:, 0], density(1) - density(-1))

    def test_changing_patch_associations_preserves_both_marginal_covariances(self):
        covariance = lambda h: h.transpose(1, 2) @ h
        torch.testing.assert_close(covariance(self.hv), covariance(self.hv.roll(2, 1)))
        positive, negative = self.full_covariance(1), self.full_covariance(-1)
        torch.testing.assert_close(positive[:, :7, :7], negative[:, :7, :7])
        torch.testing.assert_close(positive[:, 7:, 7:], negative[:, 7:, 7:])
        torch.testing.assert_close(torch.linalg.eigvalsh(positive), torch.linalg.eigvalsh(negative))
