"""Both sides vary, holding the affine offset fixed at its learned value."""

import numpy as np

from experiments.ext1_visual_error_audit import broadcast_cls_report as parts
from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    resample,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save

CASES = {
    "base": [
        ["full00", "B11", "B11"],
        ["off00", "B00", "B00"],
        ["off11", "100", "100"],
    ],
    "transfer": [["off10", "100", "B00"], ["off01", "B00", "100"]],
}


def collect():
    ref, labels = parts.collect("bias")
    z, zm = load("zero")
    _, bm = load("broadcast-bias-base")
    table = {
        "full11": ref["sketch_111"],
        "full10": ref["photo_B11"],
        "full01": ref["sketch_B11"],
    }
    np.testing.assert_array_equal(table["full11"], ref["photo_111"])
    for group, cases in CASES.items():
        a, m = load("broadcast-joint-" + group)
        verify_order(z, a)
        assert m["inputs"] == bm["inputs"] and m["group"] == group
        assert (
            m["pairs"] == cases
            and m["branch"] == parts.BRANCH
            and m["base_commit"] == BASE
        )
        assert m["seed"] == 42 and m["gpu"] == "Tesla T4" and m["seen"] == 0
        assert m["coverage"] == zm["coverage"] and m["checkpoint"] == zm["checkpoint"]
        assert m["columns"] == ["ap", "p100", "ahead", "tie", "cosine"]
        for key, _, _ in cases:
            r = a[key].astype(float)
            assert (
                r.shape == (14179, 5)
                and np.isfinite(r).all()
                and (r[:, :2] >= 0).all()
                and (r[:, :2] <= 1.00001).all()
            )
            assert (
                r[:, 2].min() >= 0
                and r[:, 3].min() >= 1
                and r[:, 2:4].sum(1).max() <= 17100
            )
            table[key] = 100 * np.column_stack(
                [r[:, :2], np.clip((10 - r[:, 2]) / r[:, 3], 0, 1)]
            )
    return table, labels


def report():
    data, labels = collect()
    w = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )

    def est(x):
        return resample(x, labels, np.ones(len(labels)), w)

    impact = []
    rows = []
    supported = []
    for name in ("full", "off"):
        a, b, c, d = [est(data[name + k]) for k in ("00", "01", "10", "11")]
        for k, r in zip(("00", "01", "10", "11"), (a, b, c, d), strict=True):
            change = r - est(data["full11"])
            rows.append([name, k, *r[0], change[0, 0], *interval(change, 1)[0]])
            print(name, k, np.round(rows[-1][2:], 5))
        q = (c - a + d - b) / 2
        g = (b - a + d - c) / 2
        np.testing.assert_allclose(q - g, c - b, rtol=0, atol=1e-10)
        np.testing.assert_allclose(q + g, d - a, rtol=0, atol=1e-10)
        for key, r in (
            ("sketch", q),
            ("photo", g),
            ("difference", q - g),
            ("interaction", d - b - c + a),
        ):
            bounds = interval(r, 8)[0]
            impact.append([name, key, r[0, 0], *bounds])
            print(name, key, np.round(impact[-1][2:], 6))
            if key == "difference":
                supported.append(bounds[0] > 0)
    save("broadcast-joint", "context states mAP P100 source10 delta low high", rows)
    save("broadcast-joint-effects", "context effect mAP low_bonf8 high_bonf8", impact)
    assert len(supported) == 2
    print("replicated asymmetry", supported)
    return all(supported)


if __name__ == "__main__":
    report()
