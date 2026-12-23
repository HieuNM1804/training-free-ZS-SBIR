"""CPU-only replay of crossed-source diagnostics and the fourteenth candidate."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit import (
    axis_report,
    candidate_ledger,
    cohort_report,
    coordinates_report,
    crossed_report,
    direction_pair_report,
    direction_report,
    routed_report,
    verify,
)
from experiments.ext1_visual_error_audit.details import DIR, sha
from experiments.ext1_visual_error_audit.verify_readout import verify_manifest

FILES = {
    "crossed": 6,
    "crossed-contrasts": 12,
    "crossed-ap": 4,
    "cohort": 6,
    "cohort-changes": 12,
    "cohort-complement": 12,
    "axis-contrasts": 9,
    "axis": 9,
    "candidates-14": 14,
    "coordinates-effects": 6,
    "coordinates": 6,
    "direction-classes": 25,
    "direction-effects": 12,
    "direction-pairs": 12,
    "direction-proxy": 8,
    "direction": 4,
    "routed-contrasts": 25,
    "routed-features": 2,
    "routed": 7,
}


def snapshot():
    files = {}
    for key, count in FILES.items():
        f = DIR.parent / (key + ".csv")
        with f.open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == count and len({tuple(r.items()) for r in rows}) == count
        assert all(None not in r and None not in r.values() for r in rows)
        if key == "candidates-14":
            assert len({r["trial"] for r in rows}) == count
            assert all(float(r["passed_primary"]) == 0 for r in rows)
            assert rows[-1]["trial"] == "routed"
            assert f.read_bytes().startswith(
                (DIR.parent / "candidates-13.csv").read_bytes()
            )
            assert max(rows, key=lambda r: float(r["mAP"]))["trial"] == "bilinear"
        files[key] = sha(f)
    return files


def algebra():
    rng = np.random.default_rng(42)
    a = rng.dirichlet(np.ones(49), size=12)
    b = rng.normal(size=(12, 64, 31))
    v = rng.normal(size=(12, 49, 64))
    m = (a[:, :, None] * v).transpose(1, 0, 2).reshape(49, 768) @ b.reshape(768, -1)
    wide = (a[:, :, None, None] * b[:, None, :, :]).reshape(-1, 31)
    np.testing.assert_allclose(v.flatten() @ wide, m.sum(0), atol=1e-10)
    np.testing.assert_allclose(
        (a * a).sum(1) @ (b * b).sum(1), (wide * wide).sum(0), atol=1e-10
    )
    u = m.sum(0) / np.linalg.norm(m.sum(0))
    p = m @ u
    p /= np.linalg.norm(p)
    r = m.T @ (np.eye(49) - np.outer(p, p)) @ m
    i, j = np.triu_indices(len(m), 1)
    pairs = p[i, None] * m[j] - p[j, None] * m[i]
    np.testing.assert_allclose(r, pairs.T @ pairs, atol=1e-10)
    np.testing.assert_allclose(r @ u, 0, atol=1e-10)
    assert np.linalg.eigvalsh(r).min() >= -1e-10


def main():
    prior = snapshot()
    algebra()
    effects, proxies = direction_report.report()
    by = {k[0]: k for k in effects}
    assert (
        by["full_minus_direction"][-2] > 0
        and by["matched_direction_minus_orthogonal"][-2] > 0
    )
    assert (
        by["direction_minus_orthogonal"][-2] < 0 < by["direction_minus_orthogonal"][-1]
    )
    assert all(r[4] < 0 < r[5] if r[2] == "across" else r[5] < 0 for r in proxies)
    assert direction_pair_report.report() == [0, 0, 0]
    assert coordinates_report.report() == [True, False]
    assert axis_report.report() == [1, 1, 1]
    keep = routed_report.report()
    assert not keep
    delta = crossed_report.report()
    assert len(delta) == 12
    approved = cohort_report.report()
    assert approved == [
        (k, t)
        for k in ("static", "native_global", "published_sketch")
        for t in ("specific", "generic")
    ]

    # The AP for every method is computed twice from two different archives.
    # 'crossed' uses archived evaluator outputs. 'cohort' uses rank-wise cost.
    def by_name(name):
        with (DIR.parent / (name + ".csv")).open(encoding="utf8", newline="") as stream:
            return {r["feature"]: float(r["mAP"]) for r in csv.DictReader(stream)}

    left, right = by_name("crossed"), by_name("cohort")
    assert len(left) == 6 and set(left) == set(right)
    for k in left:
        np.testing.assert_allclose(left[k], right[k], atol=1e-4, rtol=0)
    candidate_ledger.report()
    assert prior == snapshot()
    for name in ("transfer", "readout", "origins", "angular", "bilinear", "direction"):
        verify_manifest(name + "-sha256.txt")
    verify.main()
    print(
        "PASS | 14 archives, 19 identical tables, direction, coordinate, axis tests and 14 decisions."
    )


if __name__ == "__main__":
    main()
