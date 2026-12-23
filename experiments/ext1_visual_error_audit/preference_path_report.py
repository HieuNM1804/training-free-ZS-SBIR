"""Check identities per class, then decompose the fixed-gallery preference discrepancy."""

import numpy as np

from experiments.ext1_visual_error_audit.details import ROOT, load, sha
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save


def report():
    z, b = load("zero")
    original, im = load("individual-sketch")
    rev, _ = load("reversal-sketch")
    axis, _ = load("axis-haar")
    components = []
    margins = []
    stages = ["input"] + [
        x + str(i) for i in range(1, 12) for x in ("attention", "mlp")
    ]
    for role in ("sketch", "photo"):
        a, m = load("preference-path-" + role)
        verify_order(z, a)
        np.testing.assert_array_equal(a["fold"], original["fold"])
        assert (
            m["branch"] == im["branch"]
            and m["base_commit"] == BASE
            and m["role"] == role
        )
        assert m["seen"] == 0 and m["seed"] == 42 and m["gpu"] == "Tesla T4"
        assert (
            m["coverage"] == b["coverage"]
            and m["inputs"] == b["tensors"]
            and m["checkpoint"] == b["checkpoint"]
        )
        assert m["stages"] == stages and m["individual_sha"] == im["sha256"]
        tr = m["trajectory"]
        assert tr["source"] == sha(
            ROOT / "experiments/ext1_visual_error_audit/trajectory.py"
        )
        assert (
            tr["input"] == b["tensors"][role]
            and tr["seen"] == 0
            and tr["maximum_patch_error"] < 1e-6
        )
        np.testing.assert_allclose(a["end"], rev["energy"][:, 2], atol=1e-9, rtol=0)
        assert a["parts"].shape == a["margin"].shape == (23, 25)
        components.append(a["parts"])
        margins.append(a["margin"])
    q, p = components
    total = q + p
    np.testing.assert_allclose(total[-1], rev["energy"][:, 2], atol=1e-8, rtol=0)
    cls = z["class_id"]
    sizes = np.bincount(cls)
    np.testing.assert_allclose(
        margins[0][-1] / sizes,
        np.bincount(cls, axis["values"][:, 0, 0, 0]) / sizes,
        atol=1e-6,
        rtol=0,
    )
    weight = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )

    def changes(v):
        return np.diff(v, axis=1, prepend=0)

    qd, pd = (changes(weight @ x.T / 25) for x in (q, p))
    gap = weight @ total.T / 25
    contribution = changes(gap)
    np.testing.assert_allclose(qd + pd, contribution, atol=1e-10)
    np.testing.assert_allclose(contribution.sum(1), gap[:, -1], atol=1e-10)
    margin = (weight @ margins[0].T) / (weight @ sizes)[:, None]
    diff = changes(margin)
    low = interval(contribution, 6)
    high = interval(diff, 6)
    table = []
    primary = []
    for i, name in enumerate(stages):
        table.append(
            [
                name,
                gap[0, i],
                qd[0, i],
                pd[0, i],
                contribution[0, i],
                margin[0, i],
                diff[0, i],
            ]
        )
        if i >= 20:
            row = [
                name,
                contribution[0, i],
                *low[i],
                diff[0, i],
                *high[i],
                int(low[i, 0] > 0 and high[i, 1] < 0),
            ]
            print(name, np.round(row[1:], 8), "S P", np.round(table[-1][2:4], 8))
            primary.append(row)
    print("total", gap[0, -1], "margin", margin[0, -1])
    save(
        "preference-path",
        "stage cross_energy sketch_part photo_part increment sketch_margin margin_change",
        table,
    )
    save(
        "preference-tests",
        "stage increment low_bonf6 high_bonf6 margin_change low_margin_bonf6 high_margin_bonf6 flagged",
        primary,
    )
    return [v[0] for v in primary if v[-1]]


if __name__ == "__main__":
    report()
