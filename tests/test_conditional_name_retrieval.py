import torch
from torch.nn import functional as F

from tf_sbir import conditional_name_retrieval as api, conditional_name_residual as method


def test_index_against_expected_conditional_shifts():
    torch.manual_seed(42)
    basis = method.planes(*[F.normalize(torch.randn(17, 9)) for _ in range(2)])
    x = torch.rand(8, 17, dtype=torch.double)
    x[:4, :] *= 1e-39
    x[:4, 5] = 1.
    x[0, :] = 0.
    x[0, 5] = 1.
    x[6] = x[7]
    z = api.index(x, basis)
    actual = api.ratio(z, z)
    a = method.codes(x, basis, method.shuffled_frame(basis))
    expected = method.agreements(a, a)[2]/(a.mass@a.mass.T)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(actual, actual.T)
    torch.testing.assert_close(actual[0], torch.zeros_like(actual[0]))
    assert actual.abs().max()<=1+1e-12 and torch.linalg.eigvalsh((1+actual)*(a.mass@a.mass.T)).min()>-1e-12
    for i in range(8):
        single = api.index(x[i:i+1], basis)
        torch.testing.assert_close(api.ratio(single, z), actual[i:i+1], atol=1e-12, rtol=1e-10)
