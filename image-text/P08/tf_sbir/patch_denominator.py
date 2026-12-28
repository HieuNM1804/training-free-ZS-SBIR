"""Where the patchwise normalization multiplier becomes a pairwise signal."""

import torch
from torch.nn import functional as F

from tf_sbir.relation_origin import center, edge_code, unit, scalar_code


def split(raw, ln, grid):
    # raw = conv1 output plus position, excluding CLS. Work in fp64 for
    # cancellation when projecting out the contribution of each endpoint.
    x = center(raw.double())
    gain = ln.weight.double()
    base = center(x*gain)
    mean = base.mean(1,keepdim=True)
    local = base-mean
    mult = (x.square().mean(2,keepdim=True)+ln.eps).rsqrt()
    common = mult*mean
    residual = mult*local

    def edges(z):
        # Translation is null in the distance representation.
        t = z - z.mean(1,keepdim=True)
        return edge_code(t @ t.transpose(1,2),grid)

    # For each pair, expand both endpoints. The cross term carries its sign.
    cc,dd = edges(common), edges(residual)
    c = common - common.mean(1,keepdim=True)
    d = residual - residual.mean(1,keepdim=True)
    cd = c@d.transpose(1,2)
    interaction = edge_code(cd+cd.transpose(1,2),grid)
    final = edges(mult*base)
    scale = final.norm(dim=1,keepdim=True).clamp_min(1e-15)
    parts = torch.stack([cc,interaction,dd],1)/scale.unsqueeze(1)
    coeff = F.normalize(mean,dim=2)
    axis = ((mult*base)*coeff).sum(2,keepdim=True)*coeff
    denom = scalar_code(mult.squeeze(2),grid)
    values = dict(derived=unit(final), pooled=unit(edges(base)), multiplier=denom,
                  centered=unit(dd), crossed=unit(interaction),
                  wrong_patch=unit(edges(mult[:,grid.order]*base)),
                  parallel=unit(edges(axis)),orthogonal=unit(edges(mult*base-axis)))
    # The two axis contributions add without a mixed product since they
    # occupy orthogonal feature coordinates for all tokens in this image.
    errors = torch.stack([(parts.sum(1)-final/scale).abs().max(),
                          (unit(cc)-denom).abs().max(),
                          ((edges(axis)+edges(mult*base-axis)-final)/scale).abs().max(),
                          (unit(edges(local))-values["pooled"]).abs().max()])
    return values, parts.float(), errors
