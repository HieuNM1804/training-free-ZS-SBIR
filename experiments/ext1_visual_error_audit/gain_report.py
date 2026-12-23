"""Read-only cross-source analysis of already scored, single-image descriptors."""

import numpy as np

from experiments.ext1_visual_error_audit.affine_report import BRANCH
from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save

GROUPS = {
    "uniform": [["along", "plane", "100"], ["content", "B00", "100"]],
    "original": [["native", "B11", "111"], ["constant", "000", "B00"]],
}


def report():
    z, zm = load("zero")
    old, pm = load("individual-sketch")
    rev, _ = load("reversal-sketch")
    b, bm = load("broadcast-base")
    bb, mm = load("broadcast-bias-base")
    proj, am = load("affine-transfer")
    cross, _ = load("broadcast-joint-base")
    other, _ = load("broadcast-joint-transfer")
    prior = [*bm["inputs"], mm["inputs"][0], am["inputs"][0]]
    before_after = {
        "along": [proj["sketch"], cross["off11"]],
        "content": [other["off01"], cross["off11"]],
        "native": [bb["B11"], b["111"]],
        "constant": [b["000"], bb["B00"]],
    }
    w = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    rows = []
    tests = []
    for role, cases in GROUPS.items():
        a, m = load("gain-" + role)
        verify_order(z, a)
        assert (
            m["branch"] == BRANCH
            and m["base_commit"] == BASE
            and m["role"] == role
            and m["split"] == "sketchy_1"
        )
        assert m["seen"] == 0 and m["seed"] == 42 and m["gpu"] == "Tesla T4"
        assert m["coverage"] == zm["coverage"] and m["checkpoint"] == zm["checkpoint"]
        assert (
            m["inputs"] == prior
            and m["individual"] == pm["sha256"]
            and m["order"] == cases
        )
        assert m["gallery"] == ("100" if role == "uniform" else "111")
        assert m["energy"] == ["total", "common", "specific"]
        np.testing.assert_array_equal(old["fold"], a["fold"])
        assert a["energy"].shape == (2, 3, 25, 3) and np.isfinite(a["energy"]).all()
        for i, (name, _, _) in enumerate(cases):
            initial, final, move = a["energy"][i]
            for e in (initial, final, move):
                np.testing.assert_allclose(
                    e[:, 0], e[:, 1] + e[:, 2], atol=1e-11, rtol=0
                )
            if name == "native":
                np.testing.assert_allclose(final, rev["energy"], atol=1e-9, rtol=0)
            scores = before_after[name]
            for j, r in enumerate(scores):
                np.testing.assert_allclose(
                    a["source_score"][i, j], r[:, 4], atol=1e-6, rtol=0
                )
            delta = (
                100
                * (scores[1][:, 0].astype(float) - scores[0][:, 0].astype(float)).mean()
            )
            # All energy estimates below are expressed in millionths.
            d = (
                1e6
                * w
                @ np.column_stack(
                    [move[:, 2], move[:, 2] - move[:, 1], final[:, 2] - initial[:, 2]]
                )
                / 25
            )
            u, c = 1e6 * move[:, 1:].mean(0)
            row = [
                name,
                delta,
                u,
                c,
                c / (u + c),
                1e6 * initial[:, 2].mean(),
                1e6 * final[:, 2].mean(),
            ]
            rows.append(row)
            print(name, np.round(row[1:], 6))
            ci = interval(d, 12)
            for k, test in enumerate(("specific", "specific_minus_common", "change_H")):
                tests.append([name, test, d[0, k], *ci[k]])
                print(test, np.round(tests[-1][2:], 6))
    save("gain", "contrast delta_mAP common specific share H_before H_after", rows)
    save("gain-intervals", "contrast test estimate low_bonf12 high_bonf12", tests)
    return rows, tests


if __name__ == "__main__":
    report()
