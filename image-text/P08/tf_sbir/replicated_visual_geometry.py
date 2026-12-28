"""Image-only cross-readout geometry from different seen-photo rows."""
import torch
from torch.nn import functional as F


def frame(rows):
    mean = rows.mean(0)
    centered = rows - mean
    cov = centered.T @ centered / len(rows)
    eig, axes = torch.linalg.eigh(cov)
    ridge = eig.mean().clamp_min(torch.finfo(eig.dtype).eps)
    transform = (axes * (eig.clamp_min(0) + ridge).rsqrt()) @ axes.T
    return mean, transform


def whiten(rows, basis):
    mean, transform = basis
    return F.normalize((rows.to(mean) - mean) @ transform, dim=-1)


def edge_moment(native, patch, block=256, diagnostics=False):
    """Positive cosine of centered, regularized native features defines an edge."""
    size = len(native)
    moment = native.new_zeros((native.shape[1], patch.shape[1]))
    mass = native.new_zeros(())
    sum_native = native.new_zeros(native.shape[1])
    sum_patch = native.new_zeros(patch.shape[1])
    degrees = []
    for start in range(0, size, block):
        query = native[start:start + block]
        affinity = (query @ native.T).clamp_min(0)
        local = torch.arange(len(query), device=native.device)
        affinity[local, start + local] = 0
        degree = affinity.sum(1)
        degrees.append(degree)
        weighted_patch = affinity @ patch
        mass += degree.sum()
        sum_native += degree @ query
        sum_patch += weighted_patch.sum(0)
        moment += query.T @ weighted_patch
    if not mass.item() > 0:
        raise ValueError('Reference bank has no positive edges between different rows')
    cross = moment / mass - torch.outer(sum_native / mass, sum_patch / mass)
    if diagnostics:
        return cross, torch.cat(degrees) / mass
    return cross


class VisualGeometry:
    def __init__(self, native, patch):
        if len(native) != len(patch) or len(native) < 2:
            raise ValueError('Paired reference rows are required')
        self.native_basis = frame(native.double())
        self.patch_basis = frame(patch.double())
        u = whiten(native, self.native_basis)
        v = whiten(patch, self.patch_basis)
        perm = torch.randperm(len(v), generator=torch.Generator().manual_seed(42)).to(v.device)
        paired = (u - u.mean(0)).T @ (v - v.mean(0)) / len(v)
        cross, degree = edge_moment(u, v, diagnostics=True)
        # Match exactly the endpoint marginals of the cross-photo estimator.
        paired_degree = (u - degree @ u).T @ ((v - degree @ v) * degree[:, None])
        self.axes = {}
        for name, moment in [('paired', paired), ('paired_degree', paired_degree),
                             ('replicated', cross),
                             ('shuffled', edge_moment(u, v[perm]))]:
            left, values, right = torch.linalg.svd(moment, full_matrices=False)
            self.axes[name] = (left * values.sqrt(), right.T * values.sqrt())

    def embed(self, native, patch):
        u = whiten(native, self.native_basis)
        v = whiten(patch, self.patch_basis)
        outputs = {'native': F.normalize(native.float(), dim=-1), 'white_patch': v.float()}
        for name, (left, right) in self.axes.items():
            outputs[name] = F.normalize(u @ left + v @ right, dim=-1).float()
        return outputs
