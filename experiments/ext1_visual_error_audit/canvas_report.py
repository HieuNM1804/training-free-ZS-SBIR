"""Do identical patches carry class-level signal from other image sources?"""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save

BRANCH = "research/empty-patch-context"
NAMES = [
    "all",
    "patch",
    "cls",
    "repeated",
    "other",
    "balanced_R",
    "balanced_N",
    "conditional",
]


def collect():
    z, zm = load("zero")
    a, am = load("individual-sketch")
    _, bm = load("broadcast-base")
    d, _ = load("depth-flat-sketch")
    data = {}
    for role, old in zip(("sketch", "photo"), bm["inputs"], strict=True):
        x, m = load("canvas-" + role)
        verify_order(z, x)
        assert m["role"] == role and m["split"] == "sketchy_1" and m["reference"] == old
        assert m["order"] == (NAMES if role == "sketch" else ["all"])
        assert m["n"] == old["n"] and m["error"] < 1e-6
        assert m["base_commit"] == BASE and m["branch"] == BRANCH
        assert m["gpu"] == "Tesla T4" and m["seen"] == 0 and m["seed"] == 42
        assert m["coverage"] == zm["coverage"] and m["checkpoint"] == zm["checkpoint"]
        assert m["individual"] == am["sha256"]
        np.testing.assert_array_equal(x["fold"], a["fold"])
        if role == "sketch":
            np.testing.assert_array_equal(x["sizes"], d["stats"][:, 0])
            assert x["sizes"].min() >= 2 and x["sizes"].max() < 49
            assert len(m["groups"]) == 4 and m["groups"][0] < 1e-5
            # Separate GPU index_add reductions need not have identical summation order.
            np.testing.assert_allclose(
                x["means"][3:5], x["means"][5:7], rtol=0, atol=1e-12
            )
            assert (x["moments"][3:5] <= x["moments"][5:7] + 1e-8).all()
            print("positions", m["groups"])
        assert x["means"].shape == (len(m["order"]), 50, 768)
        assert x["moments"].shape == (len(m["order"]), 50)
        assert (x["moments"] + 1e-7 >= (x["means"] ** 2).sum(-1)).all()
        data[role] = x
    return data


def quadratic(w, m):
    return ((w @ m) * w).sum(1)


def align(w, x, x2, y):
    xy = x @ y.T
    top = w @ xy.diagonal() - quadratic(w, xy)
    vx = w @ x2 - quadratic(w, x @ x.T)
    yy = y @ y.T
    vy = w @ yy.diagonal() - quadratic(w, yy)
    assert vx.min() > 0 and vy.min() > 0
    s = top / np.sqrt(vx * vy)
    assert np.isfinite(s).all() and np.max(np.abs(s)) <= 1.000001
    # Independent evaluation of the full-data estimate with explicit centering.
    xc = x - x.mean(0)
    yc = y - y.mean(0)
    ref = (xc * yc).sum() / np.sqrt(
        (x2.sum() - 25 * (x.mean(0) ** 2).sum()) * (yc**2).sum()
    )
    np.testing.assert_allclose(ref, s[0], atol=1e-10, rtol=0)
    return s


def report():
    data = collect()
    w = (
        np.vstack(
            [
                np.ones(25, dtype=int),
                np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
            ]
        )
        / 25
    )
    q = data["sketch"]
    rows = []
    tests = []
    gate = []
    for role, a in data.items():
        values = {}
        for j, key in enumerate(NAMES):
            halves = []
            for f in range(2):
                ix = slice(f * 25, f * 25 + 25)
                iy = slice((1 - f) * 25, (1 - f) * 25 + 25)
                halves.append(
                    align(w, q["means"][j, ix], q["moments"][j, ix], a["means"][0, iy])
                )
            score = (halves[0] + halves[1]) / 2
            rows.append([role, key, halves[0][0], halves[1][0], score[0]])
            values[key] = score
            print(role, key, np.round(rows[-1][2:], 6))
        diffs = {
            "conditional": values["conditional"],
            "balanced": values["balanced_R"] - values["balanced_N"],
            "vs_patch": values["repeated"] - values["patch"],
        }
        for key, v in diffs.items():
            lo, hi = interval(v[:, None], 6)[0]
            tests.append([role, key, v[0], lo, hi])
            if role == "photo":
                gate.append(lo > 0)
            print("test", role, key, np.round(tests[-1][2:], 7))
    save("canvas", "target group first_to_second second_to_first estimate", rows)
    save("canvas-tests", "target comparison estimate low_bonf6 high_bonf6", tests)
    passed = len(gate) == 3 and all(gate)
    print("pursue R", passed)
    return passed


if __name__ == "__main__":
    report()
