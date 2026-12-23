"""Control for patch self mass via the maximum entropy table on off-diagonal entries."""
from .role_writebind import run, t


def offdiag(a):
    assert a.dtype == t.float64 and a.size(-1) == a.size(-2)
    off = a.clone()
    diag = lambda z: z.diagonal(dim1=-2, dim2=-1)
    diag(off).zero_()
    row, col = off.sum(-1), off.sum(-2)
    v = col
    # A matrix with all ones off diagonal maps x to sum(x)-x.
    for _ in range(512):
        for _ in range(8):
            u = row/(v.sum(-1, keepdim=True)-v)
            v = col/(u.sum(-1, keepdim=True)-u)
        if (u*(v.sum(-1, keepdim=True)-v)-row).abs().amax() < 1.e-12:
            break
    else:
        raise ArithmeticError('IPF for the off-diagonal support failed')
    h = u[..., :, None]*v[..., None, :]
    diag(h).copy_(diag(a))
    for dim in (-1,-2):
        assert (h.sum(dim)-a.sum(dim)).abs().amax() < 1.e-11
    return h


if __name__ == '__main__':
    run(__file__, ('00',), offdiag)
