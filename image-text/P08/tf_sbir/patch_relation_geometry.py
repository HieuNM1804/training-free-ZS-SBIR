"""Within-image patch distances modulo additive site and spatial displacement effects."""

import torch
from torch.nn import functional as F


def basis(matrix):
    u, s, _ = torch.linalg.svd(matrix.double(), full_matrices=False)
    return u[:, s > s[0]*1e-10].contiguous()


def remove(x, directions):
    return x - (x @ directions) @ directions.T


class PatchRelations:
    """No sample statistics. The only nuisance subspaces are functions of the grid."""

    def __init__(self, side=7, device="cpu"):
        n = side*side
        lhs, rhs = torch.triu_indices(n, n, 1)
        positions = torch.arange(n)
        xy = torch.stack((positions//side, positions % side), 1)

        def lags(grid):
            d = grid[rhs] - grid[lhs]
            # The two endpoints of an undirected edge are interchangeable.
            sign = torch.where((d[:, 0] < 0) | ((d[:, 0] == 0) & (d[:, 1] < 0)), -1, 1)
            _, idx = torch.unique(d*sign[:, None], dim=0, return_inverse=True)
            return F.one_hot(idx).double()

        a = (F.one_hot(lhs, n) + F.one_hot(rhs, n)).double()
        site = basis(a)
        lag = lags(xy)
        partial = basis(remove(lag.T, site).T)
        p = torch.randperm(n, generator=torch.Generator().manual_seed(42))
        scrambled = basis(remove(lags(xy[p]).T, site).T)
        assert scrambled.shape == partial.shape
        self.left, self.right = lhs.to(device), rhs.to(device)
        self.site, self.partial, self.scrambled = [m.to(device) for m in (site, partial, scrambled)]
        self.order = p.to(device)

    def descriptors(self, points):
        # x has one row per patch. The coordinate mean of each token is not
        # part of the next LayerNorm input. Keep all other within-token scales.
        x = points.double() - points.double().mean(2, keepdim=True)
        centered = x - x.mean(1, keepdim=True)
        gram = centered @ centered.transpose(1, 2)
        diag = gram.diagonal(dim1=1, dim2=2)
        distance = diag[:, self.left] + diag[:, self.right] - 2*gram[:, self.left, self.right]
        site = remove(distance, self.site)
        joint = remove(site, self.partial)
        null = remove(site, self.scrambled)
        direct = F.normalize(centered, dim=2)
        gram_unit = direct @ direct.transpose(1, 2)
        features = {"mean": x.mean(1), "cka": gram.flatten(1), "distance": distance,
                    "site": site, "joint": joint, "null": null, "site_effect": distance-site,
                    "lag_effect": site-joint, "unit": gram_unit[:, self.left, self.right]}
        return {k: F.normalize(v, dim=1).float() for k, v in features.items()}
