"""Do stronger logit effects predict bigger gains across drawings of the same source?

Diagnostics only, after independent scoring. Average over all unordered pairs
per source and then over sources, so a more frequently drawn photo has one vote.
"""

import numpy as np

from experiments.contrast_query_constraint.verify_domains import DIR, CONTRAST, SPLITS, read, sha, effect

PLAN = ("Primary test: higher share along the input axis predicts a larger visual AP contribution "
        "from replacing the logit contrast, net of its permuted counterpart. Secondary tests: "
        "combined AP, within-class wins, total change, alignment to PC1, geometric expectation "
        "and excess beyond the affine spherical prediction. No score adaptation or transfer.")


def paired_indices(source, labels):
    order = np.argsort(source, kind="stable")
    groups = np.split(order, 1+np.flatnonzero(np.diff(source[order])))
    left, right, cls = [], [], []
    for g in groups:
        assert len(np.unique(labels[g])) == 1
        if len(g) < 2:
            continue
        i, j = np.triu_indices(len(g), 1)
        left.append(g[i])
        right.append(g[j])
        cls.append(labels[g[0]])
    return np.concatenate(left), np.concatenate(right), np.array([len(x) for x in left]), np.array(cls)


def aggregate(signal, outcomes, indices):
    i, j, sizes, cls = indices
    signs = np.sign(signal[i]-signal[j])
    # Tied signals contribute zero, with the same denominator under every ordering.
    gaps = (outcomes[i]-outcomes[j])*signs[:, None]
    values = np.add.reduceat(gaps, sizes.cumsum()-sizes, axis=0)/sizes[:, None]
    assert np.isfinite(values).all() and len(values) == len(cls)
    return values, int(np.count_nonzero(signs == 0))


def outcomes(archive, kind):
    keys = ("static", "conditional", "contrast", "residual", "permuted", "other")
    fixed, base, part, other, wrong, rest = (archive[k+"_"+kind][:, [0, 5]].astype(float) for k in keys)
    signal = ((part-base)+(fixed-other))/2
    placebo = ((wrong-base)+(fixed-rest))/2
    return {"AP": (signal-placebo)[:, 0], "win": (signal-placebo)[:, 1], "total": (fixed-base)[:, 0],
            "part": signal[:, 0], "placebo": placebo[:, 0], "base": base[:, 0]}


def check(split, spherical=True):
    paths = [CONTRAST/f"transfer-full-{split}.npz", DIR/f"domains-{split}.npz"]
    if spherical:
        paths.append(DIR/f"quadrature-{split}.npz")
    arrays = []
    for path in paths:
        assert sha(path) == read(path.with_suffix(".json"))["npz_sha256"]
        with np.load(path) as a:
            arrays.append(dict(a))
        for key in ("query_index", "source_id", "class_id"):
            np.testing.assert_array_equal(arrays[0][key], arrays[-1][key])
    raw, spatial = arrays[:2]
    indices = paired_indices(raw["source_id"], raw["class_id"])
    i, j, sizes, cls = indices
    np.testing.assert_array_equal(raw["source_id"][i], raw["source_id"][j])
    assert (i < j).all() and sizes.sum() == len(i)
    print(split, "queries, sources, repeated, pairs", len(raw["source_id"]),
          len(np.unique(raw["source_id"])), len(cls), len(i))
    z = spatial["sketch"].astype(float)
    fields = {"actual": raw["ratio"][:, :, 0].mean(1, dtype=float),
              "spatial_pc": z[:, 0, 3], "permuted": raw["ratio"][:, :, 1].mean(1, dtype=float)}
    if spherical:
        geom = arrays[2]["sketch"].astype(float)
        fields["affine"] = geom[:, 3]
        fields["excess"] = fields["actual"]-geom[:, 3]
    for kind in ("visual", "combined"):
        metrics = outcomes(raw, kind)
        for name, x in fields.items():
            v, ties = aggregate(x, np.column_stack([x, *metrics.values()]), indices)
            assert (v[:, 0] >= 0).all()
            np.testing.assert_allclose(v[:, 1], v[:, 4]-v[:, 5], atol=1e-10)
            print(split, kind, name, "ties", ties, "spread", round(100*v[:, 0].mean(), 5))
            for k, y in zip(metrics, v.T[1:], strict=True):
                print(split, kind, name, k, effect(y, cls))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
