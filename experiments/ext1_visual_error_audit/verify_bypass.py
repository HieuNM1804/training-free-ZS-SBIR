"""Reproduce single-query, reciprocal, path and block-intervention tests."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit import (
    bypass_domains,
    bypass_report,
    candidate_ledger,
    individual_report,
    preference_path_report,
    reversal_report,
    verify,
)
from experiments.ext1_visual_error_audit.details import DIR, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest

FILES = {
    "individual": 7,
    "individual-tests": 5,
    "reversal": 4,
    "reversal-tests": 5,
    "reversal-energy": 1,
    "preference-path": 23,
    "preference-tests": 3,
    "bypass": 8,
    "bypass-domains": 4,
    "bypass-classes": 25,
    "bypass-contrasts": 28,
    "candidates-16": 16,
}


def snapshot():
    state = {}
    for k, n in FILES.items():
        p = DIR.parent / (k + ".csv")
        with p.open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == n and len({tuple(r.items()) for r in rows}) == n
        assert all(None not in r and None not in r.values() for r in rows)
        if k == "candidates-16":
            assert all(float(r["passed_primary"]) == 0 for r in rows)
            assert p.read_bytes().startswith(
                (DIR.parent / "candidates-15.csv").read_bytes()
            )
            assert (
                len({r["trial"] for r in rows}) == 16 and rows[-1]["trial"] == "bypass"
            )
        state[k] = sha(p)
    return state


def algebra():
    # Independent, small example for the adjoint used in preference_path.
    rng = np.random.default_rng(42)
    g = rng.normal(size=(41, 7))
    means = rng.normal(size=(6, 2, 5, 7))
    d = means @ g.T
    h = d - d.mean(2, keepdims=True)
    v = (h * h[-1, ::-1]).mean(axis=(1, 2, 3))
    psi = h[-1, ::-1] @ g / (2 * 5 * 41)
    np.testing.assert_allclose(psi.sum(1), 0, rtol=0, atol=1e-12)
    direct = (means * psi).sum((1, 2, 3))
    np.testing.assert_allclose(direct, v, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.diff(direct, prepend=0).sum(), v[-1], rtol=0, atol=1e-12
    )


def main():
    before = snapshot()
    algebra()
    one = individual_report.report()
    cross = reversal_report.report()
    assert one[0][2] < 0 < one[0][3] and all(test[2] > 0 for test in one[1:])
    assert all(test[2] > 0 for test in cross[:4]) and cross[-1][3] < 0
    assert preference_path_report.report() == ["attention11"]
    passed = bypass_report.report()
    post = bypass_domains.report()
    assert not passed and post[2][2] > 0 and post[0][2] < 0
    candidate_ledger.report()
    assert snapshot() == before
    for name in (
        "transfer",
        "readout",
        "origins",
        "angular",
        "bilinear",
        "direction",
        "correspondence",
        "bypass",
    ):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print(
        "PASS | 8 archives, 12 reproduced tables, single-query and pathway tests, 16 decisions.",
        "Candidate retained",
        bool(passed),
    )


if __name__ == "__main__":
    main()
