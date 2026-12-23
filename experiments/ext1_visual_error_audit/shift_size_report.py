"""Evaluate threshold coverage in the original observed score units."""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    verify_order,
)
from experiments.ext1_visual_error_audit.gain_report import GROUPS
from experiments.ext1_visual_error_audit.gap_report import save

BRANCH = "research/query-shift-identification"


def ratios(x):
    assert x.shape[-1] == 4 and (x.sum(axis=-1) > 0).all()
    p = 100 * x / x.sum(axis=-1, keepdims=True)
    _neither, common, local, both = np.moveaxis(p, -1, 0)
    return np.stack((common + both, local + both, local - common), axis=-1)


def report():
    z, zm = load("zero")
    split, sm = load("individual-sketch")
    classes = z["class_id"]
    w = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    rows = []
    tests = []
    sides = []
    for role, cases in GROUPS.items():
        a, m = load("shift-size-" + role)
        f, fm = load("reversals-" + role)
        verify_order(z, a)
        assert m["role"] == role and m["split"] == "sketchy_1" and m["order"] == cases
        assert (
            m["gpu"] == "Tesla T4"
            and m["branch"] == BRANCH
            and m["base_commit"] == BASE
        )
        assert (
            m["coverage"] == zm["coverage"]
            and m["seen"] == 0
            and m["seed"] == 42
            and m["checkpoint"] == zm["checkpoint"]
        )
        assert all(m[k] == fm[k] for k in ("keys", "inputs", "gallery", "triton"))
        assert m["individual"] == sm["sha256"]
        np.testing.assert_array_equal(a["fold"], split["fold"])
        for k in ("ap", "source_score"):
            np.testing.assert_array_equal(a[k], f[k])
        for k in ("costs", "counts"):
            assert (
                a[k].shape == (2, 25, 25, 2, 4)
                and np.isfinite(a[k]).all()
                and a[k].min() >= 0
            )
            assert np.all(a[k][:, np.arange(25), np.arange(25)] == 0)
        assert (a["counts"].dtype.kind in "ui") and np.array_equal(
            a["counts"] == 0, a["costs"] == 0
        )
        np.testing.assert_allclose(
            a["costs"].sum(-1), f["costs"][..., 3:], rtol=0, atol=1e-8
        )
        for idx, (name, _, _) in enumerate(cases):
            for j, kind in enumerate(("corrected", "created")):
                totals = a["costs"][idx, :, :, j].sum(1)
                counts = a["counts"][idx, :, :, j].sum((0, 1))
                cost = 100 * totals.sum(0) / len(classes)
                res = ratios(w @ totals)
                bounds = interval(res, 24)
                raw = ratios(counts)
                rows.append(
                    [name, kind, int(counts.sum()), *raw[:2], cost.sum(), *cost]
                )
                print(name, kind, "count", counts.sum(), "cost", cost.round(4))
                for pos, ref in enumerate(("G", "L", "L_minus_G")):
                    tests.append([name, kind, ref, res[0, pos], *bounds[pos]])
                    print(ref, np.round(tests[-1][3:], 4))
                for c, t in enumerate(totals):
                    assert t.sum() > 0
                    sides.append(
                        [
                            name,
                            kind,
                            c,
                            *ratios(t),
                            100 * t.sum() / np.sum(classes == c),
                        ]
                    )
    save(
        "shift-size",
        "contrast outcome count G_count_pct L_count_pct AP_mass neither only_G only_L both",
        rows,
    )
    save(
        "shift-size-intervals",
        "contrast outcome reference estimate low_bonf24 high_bonf24",
        tests,
    )
    save("shift-size-class", "contrast outcome class G L L_minus_G AP_mass", sides)
    return rows, tests, sides


if __name__ == "__main__":
    report()
