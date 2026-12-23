"""Independent checks of the finite population correction and paired means."""

import csv
from itertools import combinations

import numpy as np

from experiments.ext1_visual_error_audit import canvas_report as c
from experiments.ext1_visual_error_audit import verify
from experiments.ext1_visual_error_audit.details import DIR, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest


def rows(k):
    with (DIR.parent / (k + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def snapshot():
    state = {}
    for k, n in (("canvas", 16), ("canvas-tests", 6)):
        lines = rows(k)
        assert len(lines) == n and len({tuple(r.items()) for r in lines}) == n
        assert all(None not in r and None not in r.values() for r in lines)
        state[k] = sha(DIR.parent / (k + ".csv"))
    return state


def exhaustive():
    rng = np.random.default_rng(42)
    for n in range(1, 10):
        x = rng.standard_normal((n, 6))
        u = x.mean(0)
        for m in range(1, n + 1):
            e = np.mean(
                [
                    np.linalg.norm(x[list(idx)].mean(0)) ** 2
                    for idx in combinations(range(n), m)
                ]
            )
            expected = u @ u + (n - m) / (m * max(n - 1, 1)) * ((x - u) ** 2).sum() / n
            np.testing.assert_allclose(e, expected, rtol=0, atol=1e-12)


def check():
    data = {}
    for row in rows("canvas"):
        a, b, v = [
            float(row[k]) for k in ("first_to_second", "second_to_first", "estimate")
        ]
        np.testing.assert_allclose((a + b) / 2, v, rtol=0, atol=1e-8)
        data[row["target"], row["group"]] = v
    for r in rows("canvas-tests"):
        k = r["target"]
        expected = {
            "conditional": data[k, "conditional"],
            "balanced": data[k, "balanced_R"] - data[k, "balanced_N"],
            "vs_patch": data[k, "repeated"] - data[k, "patch"],
        }
        np.testing.assert_allclose(
            float(r["estimate"]), expected[r["comparison"]], rtol=0, atol=1e-8
        )
    return all(
        float(r["low_bonf6"]) > 0
        for r in rows("canvas-tests")
        if r["target"] == "photo"
    )


def main():
    before = snapshot()
    exhaustive()
    decision = check()
    assert c.report() == decision and not decision
    assert before == snapshot()
    for name in (
        "transfer",
        "readout",
        "origins",
        "angular",
        "bilinear",
        "direction",
        "correspondence",
        "bypass",
        "paths",
        "broadcast",
        "affine",
        "gain",
        "shift-size",
        "canvas",
    ):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print(
        "PASS | 2 identical tables, 45 exact subset moment checks. Flat-only hypothesis rejected."
    )


if __name__ == "__main__":
    main()
