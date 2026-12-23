"""Crossed-source analytical checks for direct and MLP pathway effects."""

import numpy as np

from experiments.ext1_visual_error_audit.crossed_report import geometry
from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import interval
from experiments.ext1_visual_error_audit.gap_report import save
from experiments.ext1_visual_error_audit.paths_report import (
    BASE,
    BRANCH,
    KEYS,
    verify_order,
)


def report():
    z, m = load("zero")
    original, pm = load("individual-sketch")
    old, _ = load("crossed-vectors")
    rev, _ = load("reversal-sketch")
    w = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    paths = {}
    rows = []
    for name, group in (("sketch", "base"), ("photo", "transfer")):
        a, meta = load("paths-geometry-" + name)
        baseline, info = load("paths-" + group)
        verify_order(z, a)
        assert (
            meta["branch"] == BRANCH
            and meta["base_commit"] == BASE
            and meta["role"] == name
        )
        assert meta["seen"] == 0 and meta["seed"] == 42 and meta["gpu"] == "Tesla T4"
        assert (
            meta["coverage"] == m["coverage"] and meta["checkpoint"] == m["checkpoint"]
        )
        assert meta["inputs"] == info["inputs"] and meta["individual"] == pm["sha256"]
        assert meta["order"] == KEYS and meta["energy"] == [
            "total",
            "common",
            "specific",
        ]
        np.testing.assert_array_equal(a["fold"], original["fold"])
        np.testing.assert_allclose(a["gram"][-1], old["gram"][0], rtol=0, atol=1e-10)
        np.testing.assert_allclose(a["energy"][-1], rev["energy"], rtol=0, atol=1e-9)
        conditions = {}
        for j, k in enumerate(KEYS):
            np.testing.assert_allclose(
                a["source_score"][j], baseline[k][:, 4], rtol=0, atol=1e-6
            )
            gram = a["gram"][j]
            e = a["energy"][j]
            np.testing.assert_allclose(e[:, 0], e[:, 1] + e[:, 2], atol=1e-11, rtol=0)
            s = geometry(gram, w)
            v = np.column_stack([s[:, 3:5], w @ e[:, 2] / 25])
            rows.append([name, k, *v[0]])
            conditions[k] = v
        x, y, t, u = [conditions[k] for k in KEYS]
        direct = (t - x + u - y) / 2
        mediated = (y - x + u - t) / 2
        np.testing.assert_allclose(direct + mediated, u - x, rtol=0, atol=1e-11)
        paths[name] = {"direct": direct, "mlp": mediated}

    save("paths-geometry", "side corner L relative H", rows)
    tests = []
    for role in ("direct", "mlp"):
        first = paths["sketch"][role]
        second = paths["photo"][role]
        delta = first - second
        bounds = interval(delta, 6)
        for j, kind in enumerate(("L", "relative", "H")):
            tests.append(
                [role, kind, first[0, j], second[0, j], delta[0, j], *bounds[j]]
            )
            print(role, kind, np.round(tests[-1][2:], 9))
    save(
        "paths-geometry-effects",
        "path measure sketch photo difference low_bonf6 high_bonf6",
        tests,
    )
    return tests


if __name__ == "__main__":
    report()
