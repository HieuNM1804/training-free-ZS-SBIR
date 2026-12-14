import torch
from torch.nn import functional as F

from tf_sbir.displacement_quotient import controls, descriptor
from tf_sbir.patch_relation_geometry import PatchRelations, remove


def test_orthogonal_invariance_and_closest_representative():
    mod = PatchRelations(4)
    gen = torch.Generator().manual_seed(42)
    z = F.normalize(remove(torch.randn(7, 120, dtype=torch.double, generator=gen), mod.site))
    p = mod.partial
    phi, direction, norm = controls(z, p)
    parallel = (z @ p) @ p.T
    residual = z-parallel
    torch.testing.assert_close(norm, parallel.norm(dim=1))
    torch.testing.assert_close(direction @ p.T, F.normalize(parallel))
    torch.testing.assert_close(phi.norm(dim=1), torch.ones_like(norm))
    for k in range(6):
        # A Householder map on the complement sends row k's residual orientation
        # to that of k+1 while fixing every vector in the displacement subspace.
        u = F.normalize(residual, dim=1)
        v = F.normalize(u[k]-u[k+1], dim=0)
        transformed = z - 2*(z @ v)[:, None]*v
        torch.testing.assert_close(descriptor(transformed, p), phi, atol=1e-12, rtol=0)
        torch.testing.assert_close(transformed[k] @ z[k+1], phi[k] @ phi[k+1], atol=1e-12, rtol=0)
    assert (phi @ phi.T >= (z @ z.T) - 1e-12).all()
