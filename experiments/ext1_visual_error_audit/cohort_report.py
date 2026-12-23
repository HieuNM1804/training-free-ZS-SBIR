"""Reconcile all ranks to the stored scores before attributing changes to fixed cohorts."""

import numpy as np

from experiments.ext1_visual_error_audit.burden_report import top10
from experiments.ext1_visual_error_audit.crossed_report import (
    BASE,
    REFS,
    interval,
    verify_order,
)
from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.gap_report import save


def masks(anchor):
    gl = anchor["photo_class"]
    view = {}
    for role in ("specific", "generic", "difficult"):
        view[role] = np.zeros((2, 25, len(gl)))
    for f in (0, 1):
        for j in range(25):
            ix = gl == j
            v = anchor["sums"][1 - f, :, :, 0][:, ix].astype(float)
            own = (np.arange(25) == j)[:, None]
            wrong = ~own
            baseline = top10(v)
            other = top10(((v * wrong).sum(0, keepdims=True) - v * wrong) / 23)
            view["specific"][f][:, ix] = baseline * wrong
            view["generic"][f][:, ix] = other * wrong
            view["difficult"][f][:, ix] = baseline * own
    for name, w in view.items():
        frac = (
            100
            * (w * anchor["sums"][:, :, :, 0]).sum()
            / anchor["sums"][:, :, :, 0].sum(dtype=np.float64)
            * 2
        )
        expected = {"specific": 35.641, "generic": 25.986, "difficult": 18.229}[name]
        assert abs(frac - expected) < 0.001
        print(name, "source-balanced control", round(frac, 6))
    return view


def collect():
    z, zm = load("zero")
    prev, _ = load("burden-cost")
    group = masks(prev)
    cls = z["class_id"]
    own = prev["photo_class"][None, None, :] == np.arange(25)[None, :, None]
    ids = 25 * prev["fold"][z["source_id"]] + cls
    totals = {}
    for role, keys in REFS.items():
        a, m = load("cohort-" + role)
        verify_order(z, a)
        np.testing.assert_array_equal(a["fold"], prev["fold"])
        assert (
            m["seed"] == 42
            and m["role"] == role
            and m["gpu"] == "Tesla T4"
            and m["seen"] == 0
        )
        assert (
            m["coverage"] == zm["coverage"]
            and m["inputs"] == zm["tensors"]
            and m["checkpoint"] == zm["checkpoint"]
        )
        assert (
            m["branch"] == "research/crossed-class-distances"
            and m["base_commit"] == BASE
            and m["keys"] == list(keys)
        )
        assert a["sums"].shape == (len(keys), 2, 25, 17100) and a["sums"].min() >= 0
        for j, (key, ref) in enumerate(keys.items()):
            old, _ = load(ref)
            verify_order(z, old)
            gap = a["loss"][j]
            err = abs(1.0 - gap - old[key][:, 0]).max()
            assert err <= 1e-6
            record = a["sums"][j]
            full = np.bincount(ids, gap, minlength=50).reshape(2, 25)
            for side in (own, ~own):
                np.testing.assert_allclose(
                    (record * side).sum(2), full, atol=1e-8, rtol=0
                )
            vals = np.column_stack(
                [full.sum(0), *[(record * mask).sum((0, 2)) for mask in group.values()]]
            )
            totals[key] = vals
            print(key, "max AP error", round(err, 10))
    return cls, totals, list(group)


def report():
    cls, totals, names = collect()
    w = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.full(25, 1 / 25), size=50000),
        ]
    )
    n = (w @ np.bincount(cls))[:, None]
    rows = []
    state = {}
    for k, values in totals.items():
        x = (w @ values) / n
        assert np.all(x[:, 0] > 0) and np.all(x[:, 1:] <= x[:, :1])
        state[k] = x
        rows.append([k, 100 * (1 - x[0, 0]), *x[0], *(100 * x[0, 1:] / x[0, 0])])
    save(
        "cohort",
        "feature mAP total specific generic difficult specific_percent generic_percent difficult_percent",
        rows,
    )
    out = []
    decisions = []
    paired = []
    for key, ref in [
        ("static", "fixed"),
        ("routed", "static"),
        ("native_global", "global"),
        ("published_sketch", "native_global"),
    ]:
        before, after = state[ref], state[key]
        gain = 100 * (before - after)
        expected = gain[:, :1] * before[:, 1:] / before[:, :1]
        beyond = gain[:, 1:] - expected
        bounds = interval(beyond, 12)
        split = np.column_stack([gain[:, 1:], gain[:, :1] - gain[:, 1:]])
        np.testing.assert_allclose(
            split[:, :3] + split[:, 3:],
            np.repeat(gain[:, :1], 3, axis=1),
            rtol=0,
            atol=1e-10,
        )
        joint = interval(split, 24)
        for i, label in enumerate(names):
            paired.append(
                [
                    key,
                    ref,
                    label,
                    split[0, i],
                    *joint[i],
                    split[0, i + 3],
                    *joint[i + 3],
                ]
            )
        for i, label in enumerate(names):
            item = [
                key,
                ref,
                label,
                gain[0, 0],
                gain[0, 1 + i],
                expected[0, i],
                beyond[0, i],
                *bounds[i],
            ]
            out.append(item)
            if gain[0, 1 + i] > 0 and bounds[i, 0] > 0:
                decisions.append((key, label))
            print(key, label, np.round(item[3:], 5))
    save(
        "cohort-changes",
        "feature reference group delta_total delta_group expected excess low_bonf12 high_bonf12",
        out,
    )
    save(
        "cohort-complement",
        "feature reference group inside low_bonf24 high_bonf24 outside low_outside_bonf24 high_outside_bonf24",
        paired,
    )
    print("positive", decisions)
    return decisions


if __name__ == "__main__":
    report()
