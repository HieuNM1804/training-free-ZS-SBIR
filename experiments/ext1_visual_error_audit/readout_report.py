"""Class-paired component contrasts on the original readout. No class-dependent intervention."""

import numpy as np

from experiments.ext1_visual_error_audit.details import ci, load
from experiments.ext1_visual_error_audit.disjoint_report import analysis
from experiments.ext1_visual_error_audit.gap_report import save


def direction(a, split, draws):
    gram = a["gram"]
    agg = gram.sum((2, 5))
    ref = split["gram"][-1]
    np.testing.assert_allclose(agg, ref, atol=2e-6, rtol=0)
    f, cl = a["fold"], a["photo_class"]
    count = np.stack([np.bincount(cl[f == v]) for v in (0, 1, 0, 1, 2)])
    w = draws / 25
    ref_dir = analysis(ref, w, count)["extra_photo_direction"]

    def length(k):
        t = agg[k, :, k, :]
        left = w @ t
        return np.sqrt(t.diagonal() - 2 * left + (w * left).sum(1, keepdims=True))

    wt = count[4].astype(float)
    target = np.eye(25) - (1 - np.eye(25)) * wt[None, :] / (wt.sum() - wt[:, None])

    def component(k, j):
        t = gram[k, :, j, 4, :, :].sum(-1) @ target.T
        return t.diagonal() - w @ t

    by_side = []
    for i in (0, 1):
        q, g = length(i), length(i + 2)
        vs = []
        for j in range(3):
            diff = (component(i, j) / q - component(i + 2, j) / g) * (q + g) / 2
            vs.append((diff * w).sum(1))
        by_side.append(np.stack(vs, axis=1))
    out = np.mean(by_side, axis=0)
    np.testing.assert_allclose(out.sum(1), ref_dir, atol=2e-6, rtol=0)
    return out


def intervals(t):
    bounds = ci(t[1:])
    adjusted = np.quantile(t[1:], [0.025 / 6, 1 - 0.025 / 6], axis=0).T
    return np.column_stack([t[0], bounds, adjusted])


def report():
    a, m = load("readout-parts")
    z, zm = load("zero")
    split, _ = load("disjoint-patch")
    prev, _ = load("head-accounting")
    assert m["split"] == "sketchy_1" and m["seed"] == 42 and m["seen"] == 0
    assert m["base_commit"] == "e04f01ef40504c31c564b8cfdf6853175ac83488"
    assert m["branch"] == "research/readout-contrast-audit"
    assert m["coverage"] == zm["coverage"] and m["checkpoint"] == zm["checkpoint"]
    assert m["terms"] == ["uniform", "shared", "specific"] and m["contrasts"] == [
        "wrong",
        "category",
        "source",
        "inversions",
    ]
    for role, v in zip(("sketch", "photo"), m["inputs"], strict=True):
        assert (
            v["role"] == role
            and v["worst"] < 1e-5
            and v["cache"]["input"] == zm["tensors"][role]
        )
        assert v["branch"] == m["branch"] and v["base_commit"] == m["base_commit"]
    for k in ("source_id", "class_id", "photo_class"):
        np.testing.assert_array_equal(a[k], z[k])
    np.testing.assert_array_equal(a["fold"], split["fold"])
    np.testing.assert_array_equal(a["loss"], prev["loss"])
    np.testing.assert_allclose(a["total"], prev["total"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(a["matrix"].sum((2, 3)), a["total"], atol=4e-6, rtol=0)
    draws = np.vstack(
        [
            np.ones(25),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=5000),
        ]
    )
    effects = intervals(direction(a, split, draws))
    labels = a["class_id"]
    table = np.zeros((25, 4, 3, 3))
    np.add.at(table, labels, a["matrix"])
    mean = (
        (draws @ table.reshape(25, -1)) / (draws @ np.bincount(labels))[:, None]
    ).reshape(-1, 4, 3, 3)
    rows, decisions = [], []
    print("direction and both CIs", effects.round(5))
    for side, axis in (("sketch", 3), ("photo", 2)):
        side_effects = mean.sum(axis)
        total = side_effects.sum(2, keepdims=True)
        assert total.min() > 0
        shares = 100 * side_effects / total
        diff = intervals(shares[:, 3] - shares[:, 1])
        for j, term in enumerate(m["terms"]):
            for k, name in enumerate(m["contrasts"]):
                rows.append(
                    [
                        side,
                        term,
                        name,
                        side_effects[0, k, j],
                        shares[0, k, j],
                        *ci(shares[1:, k, j : j + 1])[0],
                    ]
                )
            print(
                side,
                term,
                "class and errors",
                shares[0, [1, 3], j].round(2),
                "diff",
                diff[j].round(3),
            )
            if side == "sketch":
                keep = effects[j, -1] < 0 and diff[j, -2] > 0
                decisions.append([term, *effects[j], *diff[j], int(keep)])
                print(term, "eligible", keep)
    save(
        "readout-parts", "side term contrast contribution share_percent low high", rows
    )
    save(
        "readout-tests",
        "term angle angle_low angle_high angle_bonf_low angle_bonf_high excess excess_low excess_high excess_bonf_low excess_bonf_high eligible",
        decisions,
    )


if __name__ == "__main__":
    report()
