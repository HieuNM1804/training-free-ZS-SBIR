"""Nested attribution of all pairwise score differences. Diagnostic labels enter only here."""

import torch


def energies(query, candidate, group, source, references):
    """Mean square on photo pairs up to the shared factor 2m/(m-1).

    For a fixed query, subtracting its row mean is exactly equivalent to
    averaging squared differences over all candidate pairs up to that factor.
    The Gram representation avoids materializing any pairwise score differences.
    """
    x = query.double()
    y = candidate.double()
    y = y - y.mean(0, keepdim=True)
    cov = y.T @ y / len(y)
    mean = x.mean(0, keepdim=True)

    def means(ids):
        unique, inverse, n = torch.unique(ids, sorted=True, return_inverse=True, return_counts=True)
        values = x.new_zeros(len(unique), x.shape[1])
        values.index_add_(0, inverse, x)
        return (values/n[:, None])[inverse], n[inverse, None]

    classes, sizes = means(group)
    sources, _ = means(source)
    other = (len(x)*mean - classes*sizes)/(len(x) - sizes)

    def energy(v):
        return ((v @ cov)*v).sum(1)

    common = energy(mean).expand(len(query))
    bins = [common, energy(classes - mean), energy(sources - classes), energy(x - sources)]
    total = energy(x)
    assert torch.allclose(torch.stack(bins).sum(), total.sum(), rtol=1e-9, atol=1e-12)
    errors = {"other_class": energy(x - other)}
    for tag, ref in references.items():
        errors[tag] = energy(x - ref.double())
    return {"total": total, **dict(zip(("common", "class", "source", "redraw"), bins, strict=True)),
            **{"error_"+k: v for k, v in errors.items()}}
