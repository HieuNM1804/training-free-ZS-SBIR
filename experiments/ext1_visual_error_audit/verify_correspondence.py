"""Replay the two photo diagnostics, the query-independent ordering bound and trial 15."""

import csv
import itertools

import numpy as np

from experiments.ext1_visual_error_audit import (
    candidate_ledger,
    content_free_report,
    correspondence_report,
    order_bound,
    response_report,
    verify,
)
from experiments.ext1_visual_error_audit.details import DIR, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest

FILES = {
    "content-free-means": 1,
    "content-free-pairs": 3,
    "content-free-tests": 6,
    "order-bound": 6,
    "order-contrasts": 18,
    "response-classes": 50,
    "response-coverage": 75,
    "response": 30,
    "correspondence": 7,
    "correspondence-contrasts": 25,
    "correspondence-features": 2,
    "candidates-15": 15,
}


def snapshot():
    state = {}
    for name, n in FILES.items():
        f = DIR.parent / (name + ".csv")
        with f.open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == n and len({tuple(r.items()) for r in rows}) == n
        assert all(None not in r and None not in r.values() for r in rows)
        if name == "candidates-15":
            assert all(float(r["passed_primary"]) == 0 for r in rows)
            assert (
                rows[-1]["trial"] == "correspondence"
                and len({r["trial"] for r in rows}) == 15
            )
            assert f.read_bytes().startswith(
                (DIR.parent / "candidates-14.csv").read_bytes()
            )
        state[name] = sha(f)
    return state


def algebra():
    rng = np.random.default_rng(42)
    a = rng.dirichlet(np.ones(5), size=4)
    v = rng.normal(size=(4, 5, 12))
    x = v - v.mean(1, keepdims=True)
    z = a - a.mean(1, keepdims=True)
    k = z @ z.T
    variance = np.einsum("hk,hij,kij->j", k, x, x) / 4
    scores = np.array(
        [
            np.einsum("hi,hij->j", a, v[:, list(p)])
            for p in itertools.permutations(range(5))
        ]
    )
    np.testing.assert_allclose(scores.var(0), variance, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        scores[0] - scores.mean(0), np.einsum("hi,hij->j", z, x), rtol=0, atol=1e-12
    )
    # Check both bounds over every strict order on a tiny population.
    costs = rng.uniform(size=(6, 8))
    left, right = np.triu_indices(len(costs), 1)
    d = costs[left] - costs[right]
    for y in (d, np.sign(d)):
        lim = abs(y.sum(1)).sum()
        best = max(
            float(np.sign(p[left] - p[right]) @ y.sum(1))
            for p in np.array(list(itertools.permutations(range(6))))
        )
        assert best <= lim + 1e-12
        if y is d:
            np.testing.assert_allclose(lim, best, atol=1e-12, rtol=0)


def main():
    baseline = snapshot()
    algebra()
    assert response_report.report() == [False, False]
    assert not content_free_report.report()
    assert order_bound.report() == [[True] * 3] * 2
    assert not correspondence_report.report()
    candidate_ledger.report()
    assert snapshot() == baseline
    for name in (
        "transfer",
        "readout",
        "origins",
        "angular",
        "bilinear",
        "direction",
        "correspondence",
    ):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print(
        "PASS | 6 archives, 12 identical tables, two exhaustive algebra checks and 15 decisions."
    )


if __name__ == "__main__":
    main()
