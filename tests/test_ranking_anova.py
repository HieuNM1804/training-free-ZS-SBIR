from itertools import combinations

import torch
from tf_sbir.ranking_anova import energies


def test_all_pair_differences_unequal_class_sizes_and_duplicate_photos():
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(9, 10, dtype=torch.double, generator=rng)
    g = torch.randn(5, 10, dtype=torch.double, generator=rng)
    g[-1] = g[-2]
    src = torch.tensor([0, 0, 1, 1, 1, 2, 2, 3, 4])
    cls = torch.tensor([0, 0, 1, 1, 2])[src]
    ref = torch.randn(10, dtype=torch.double, generator=rng)
    r = energies(q, g, cls, src, {"fixed": ref})
    diffs = torch.stack([g[i] - g[j] for i, j in combinations(range(len(g)), 2)]).T
    a = q @ diffs
    b = a.mean(0).expand_as(a)
    c = torch.stack([a[cls == label].mean(0) for label in cls])
    m = torch.stack([a[src == label].mean(0) for label in src])
    other = torch.stack([a[cls != label].mean(0) for label in cls])
    for key, part in {"total": a, "common": b, "class": c-b, "source": m-c, "redraw": a-m,
                      "error_other_class": a-other, "error_fixed": a-ref@diffs}.items():
        torch.testing.assert_close(2*len(g)/(len(g)-1)*r[key], part.square().mean(1))
    repeated = energies(q, g+ref, cls, src, {"fixed": ref})
    for key in r:
        torch.testing.assert_close(r[key], repeated[key])
