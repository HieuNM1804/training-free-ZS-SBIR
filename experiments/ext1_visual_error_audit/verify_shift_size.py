"""Reconcile post-retrieval margin tests with the exact frozen flip costs."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit import shift_size_report, verify
from experiments.ext1_visual_error_audit.details import DIR, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest

TABLES = {"shift-size": 8, "shift-size-intervals": 24, "shift-size-class": 200}


def read(name):
    with (DIR.parent / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def snapshot():
    info = {}
    for name, n in TABLES.items():
        rows = read(name)
        assert len(rows) == n and len({tuple(r.items()) for r in rows}) == n
        assert all(None not in r and None not in r.values() for r in rows)
        info[name] = sha(DIR.parent / (name + ".csv"))
    return info


def check():
    old = {r["contrast"]: r for r in read("flips-costs")}
    ref = {
        (r["contrast"], r["outcome"], r["reference"]): float(r["estimate"])
        for r in read("shift-size-intervals")
    }
    cls = read("shift-size-class")
    for r in read("shift-size"):
        name = r["contrast"]
        kind = r["outcome"]
        assert sorted(
            float(t["class"])
            for t in cls
            if t["contrast"] == name and t["outcome"] == kind
        ) == list(range(25))
        a, b, c, d = [float(r[k]) for k in ("neither", "only_G", "only_L", "both")]
        mass = float(r["AP_mass"])
        np.testing.assert_allclose(
            mass, float(old[name]["strict_" + kind]), atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(a + b + c + d, mass, atol=1e-8, rtol=0)
        for k, v in (("G", b + d), ("L", c + d), ("L_minus_G", c - b)):
            np.testing.assert_allclose(
                ref[name, kind, k], 100 * v / mass, rtol=0, atol=1e-7
            )
    x = np.array([[1, 2, 3, 4], [5, 5, 0, 0], [0, 100, 0, 0]])
    np.testing.assert_allclose(
        shift_size_report.ratios(x),
        [[60, 70, 10], [50, 0, -50], [100, 0, -100]],
        rtol=0,
        atol=1e-10,
    )


def main():
    before = snapshot()
    check()
    shift_size_report.report()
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
    ):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print(
        "PASS | All 3 threshold tables reproduce. AP mass agrees for every class pair."
    )


if __name__ == "__main__":
    main()
