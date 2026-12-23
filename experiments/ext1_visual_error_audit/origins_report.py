"""Estimate empirical contributions under class resampling, using no images on the host."""

import numpy as np

from experiments.ext1_visual_error_audit.details import ci, load
from experiments.ext1_visual_error_audit.gap_report import save
from experiments.ext1_visual_error_audit.readout_report import direction

GROUPS = ["rgb", "within", "position", "constant", "attention", "mlp", "beta"]


def assignment(terms):
    p = np.zeros((len(terms), len(GROUPS)))
    for i, t in enumerate(terms):
        names = [g for g in GROUPS if t.startswith(g)]
        assert len(names) == 1
        p[i, GROUPS.index(names[0])] = 1
    assert np.array_equal(p.sum(0), [1, 1, 1, 1, 11, 11, 1])
    return p


def angles(r, cross, draws):
    full = r["gram"].sum((2, 5))
    w = draws / 25

    def length(k):
        t = full[k, :, k, :]
        left = w @ t
        return np.sqrt(t.diagonal() - 2 * left + (w * left).sum(1, keepdims=True))

    n = np.bincount(r["photo_class"][r["fold"] == 2]).astype(float)
    target = np.eye(25) - (1 - np.eye(25)) * n[None, :] / (n.sum() - n[:, None])

    def value(k, coeff):
        # Subtract the resampled class center before projection to the fixed class contrast.
        t = cross[k].transpose(1, 0, 2) @ target.T
        diag = t.diagonal(axis1=1, axis2=2)
        out = coeff @ diag.T
        for j, mat in enumerate(t):
            out[:, j] -= (coeff * (w @ mat)).sum(1)
        return out

    rows = []
    for i in (0, 1):
        q, g = length(i), length(i + 2)
        z = w * (q + g) / 2
        rows.append(value(i, z / q) - value(i + 2, z / g))
    return np.mean(rows, axis=0)


def shares(r, sums, draws):
    counts = np.bincount(r["class_id"])
    scale = draws @ counts
    total = np.zeros((25, 4))
    np.add.at(total, r["class_id"], r["total"])
    denom = (draws @ total) / scale[:, None]
    assert denom.min() > 0
    v = (draws @ sums.reshape(25, -1)).reshape(-1, 4, sums.shape[-1]) / scale[
        :, None, None
    ]
    return 100 * v / denom[:, :, None]


def report():
    a, m = load("origins")
    r, rm = load("readout-parts")
    split, _ = load("disjoint-patch")
    assert (
        m["branch"] == "research/uniform-write-origins"
        and m["base_commit"] == rm["base_commit"]
    )
    for k in ("seed", "coverage", "seen", "checkpoint", "contrasts"):
        assert m[k] == rm[k]
    assert [v["original"] for v in m["inputs"]] == rm["inputs"]
    assert max(q["worst"] for q in m["inputs"]) < 2e-5
    for k in ("fold", "photo_class", "source_id", "class_id", "loss"):
        np.testing.assert_array_equal(a[k], r[k])
    np.testing.assert_allclose(a["total"], r["total"], atol=1e-6, rtol=0)
    target = r["matrix"][:, :, 0, :].sum(-1)
    np.testing.assert_allclose(a["reconstruction"], target, atol=3e-6, rtol=0)
    ref = r["gram"][:4, :, 0, 4, :, :].sum(-1)
    np.testing.assert_allclose(a["cross"].sum(2), ref, atol=3e-6, rtol=0)
    p = assignment(m["terms"])
    draws = np.vstack(
        (
            np.ones(25),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        )
    )
    group_cross = np.einsum("acik,ij->acjk", a["cross"], p)
    ang = angles(r, group_cross, draws)
    part = shares(r, a["sums"] @ p, draws)
    ref_ang = direction(r, split, draws[:5001])[:, 0]
    ref_sums = np.zeros((25, 4, 1))
    np.add.at(ref_sums[:, :, 0], r["class_id"], target)
    ref_part = shares(r, ref_sums, draws[:5001])[:, :, 0]
    e1 = abs(ang[:5001].sum(1) - ref_ang).max()
    e2 = abs(part[:5001].sum(2) - ref_part).max()
    print("reconstruction", e1, e2)
    assert e1 < 2e-6 and e2 < 1e-4
    delta = part[:, 3] - part[:, 1]

    def stats(values):
        bounds = np.quantile(values[1:], [0.025 / 14, 1 - 0.025 / 14], axis=0).T
        return np.column_stack((values[0], ci(values[1:5001]), bounds))

    sa, sd = stats(ang), stats(delta)
    rows = []
    for i, name in enumerate(GROUPS):
        keep = sa[i, 4] < 0 and sd[i, 3] > 0
        print(
            name,
            "angle",
            sa[i, [0, 3, 4]].round(5),
            "shares",
            part[0, [1, 3], i].round(3),
            "excess",
            sd[i, [0, 3, 4]].round(3),
            keep,
        )
        rows.append([name, *sa[i], *part[0, :, i], *sd[i], int(keep)])
    save(
        "origins",
        "group angle low high bonf_low bonf_high wrong category source errors excess excess_low excess_high excess_bonf_low excess_bonf_high eligible",
        rows,
    )
    by_layer = angles(r, a["cross"], draws[:1])[0]
    layer_shares = shares(r, a["sums"], draws[:1])[0]
    np.testing.assert_allclose(by_layer @ p, ang[0], atol=1e-10)
    np.testing.assert_allclose(layer_shares @ p, part[0], atol=1e-10)
    save(
        "origins-layers",
        "term angle wrong category source errors excess",
        [
            [
                k,
                by_layer[i],
                *layer_shares[:, i],
                layer_shares[3, i] - layer_shares[1, i],
            ]
            for i, k in enumerate(m["terms"])
        ],
    )


if __name__ == "__main__":
    report()
