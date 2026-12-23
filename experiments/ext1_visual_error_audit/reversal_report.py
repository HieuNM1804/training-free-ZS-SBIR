"""Reciprocal inter-domain checks on nonmatching photo pairs."""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save


def report():
    prev, _ = load("individual-sketch")
    groups = []
    energies = []
    lines = []
    for role in ("sketch", "source"):
        a, m = load("reversal-" + role)
        verify_order(prev, a)
        _, base = load("individual-" + role)
        for k in (
            "base_commit",
            "branch",
            "inputs",
            "coverage",
            "checkpoint",
            "aux",
            "metrics",
            "gpu",
            "seen",
            "seed",
            "role",
        ):
            assert m[k] == base[k]
        assert m["base_commit"] == BASE and m["energy"] == [
            "total",
            "common",
            "specific",
        ]
        np.testing.assert_array_equal(a["pairs"], prev["pairs"])
        np.testing.assert_array_equal(a["fold"], prev["fold"])
        assert a["scores"].shape == (25, 2, 2, 3) and abs(a["scores"]).max() <= 1.00001
        s = a["scores"].mean(1)
        groups.append(s)
        energies.append(a["energy"])
        for j, k in enumerate(("sketch", "source")):
            rows = [role, k, *s[:, j].mean(0)]
            lines.append(rows)
            print(*rows[:2], np.round(rows[2:], 6))
    save("reversal", "target predictor weighted ordinal demeaned", lines)
    np.testing.assert_allclose(*energies, rtol=0, atol=1e-13)
    e = energies[0]
    np.testing.assert_allclose(e[:, 0], e[:, 1:].sum(1), atol=1e-12, rtol=0)
    w = (
        np.vstack(
            [
                np.ones(25, dtype=int),
                np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
            ]
        )
        / 25
    )
    x, y = groups
    delta = np.column_stack(
        [
            (x[:, 0] - x[:, 1])[:, [0, 2]],
            (y[:, 1] - y[:, 0])[:, [0, 2]],
            e[:, 1] - e[:, 2],
        ]
    )
    vals = w @ delta
    ci = interval(vals, 5)
    rows = []
    for j, k in enumerate(
        (
            "sketch",
            "sketch_demeaned",
            "source",
            "source_demeaned",
            "common_minus_specific",
        )
    ):
        rows.append([k, vals[0, j], *ci[j]])
        print(k, np.round(rows[-1][1:], 8))
    save("reversal-tests", "measure mean low_bonf5 high_bonf5", rows)
    energy = w @ e
    assert energy[:, 0].min() > 0
    ratio = energy[:, 1] / energy[:, 0]
    result = [*energy[0], ratio[0], *interval(ratio, 1)]
    print("energy", np.round(result, 7))
    save("reversal-energy", "total common specific fraction low high", [result])
    return rows


if __name__ == "__main__":
    report()
