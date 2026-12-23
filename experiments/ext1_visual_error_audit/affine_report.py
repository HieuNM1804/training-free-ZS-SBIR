"""Paired class inference for the projection and its single-constraint controls."""

import numpy as np

from experiments.ext1_visual_error_audit import broadcast_joint_report, paths_report
from experiments.ext1_visual_error_audit.details import (
    DIR,
    ROOT,
    ci,
    cluster,
    load,
    sha,
)
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    resample,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save

BRANCH = "research/affine-invariant-write"
CASES = {
    "base": [
        ["plane", "plane", "plane"],
        ["token", "token", "token"],
        ["oru", "oru", "oru"],
    ],
    "transfer": [
        ["parallel", "parallel", "parallel"],
        ["sketch", "plane", "uniform"],
        ["photo", "uniform", "plane"],
    ],
}


def collect():
    z, zm = load("zero")
    joint, labels = broadcast_joint_report.collect()
    old, cls = paths_report.collect()
    np.testing.assert_array_equal(labels, cls)
    np.testing.assert_array_equal(joint["full11"], old["photo_11"])
    _, prev = load("broadcast-base")
    vals = {"fixed": joint["full11"], "uniform": joint["off11"]}
    logs = []
    for group, cases in CASES.items():
        a, m = load("affine-" + group)
        verify_order(z, a)
        assert (
            m["branch"] == BRANCH and m["group"] == group and m["base_commit"] == BASE
        )
        assert (
            m["seed"] == 42
            and m["seen"] == 0
            and m["gpu"] == "Tesla T4"
            and m["split"] == "sketchy_1"
        )
        assert m["coverage"] == zm["coverage"] and m["checkpoint"] == zm["checkpoint"]
        assert m["pairs"] == cases and m["columns"] == [
            "ap",
            "p100",
            "ahead",
            "tie",
            "cosine",
        ]
        logs.append(m["inputs"])
        for meta, before in zip(m["inputs"], prev["inputs"], strict=True):
            assert meta["base_commit"] == BASE and meta["branch"] == BRANCH
            assert meta["prior"] == before["sha256"] and all(
                meta[k] == before[k] for k in ("original", "reference", "role", "n")
            )
            assert meta["errors"] == {"uniform": 0.0, "fixed": 0.0}
            assert meta["source"] == sha(
                ROOT / "experiments/ext1_visual_error_audit/mvp/affine.py"
            )
            assert meta["plan"] == sha(DIR.parent / "affine-protocol.md")
        for key, _, _ in cases:
            r = a[key].astype(float)
            assert (
                r.shape == (14179, 5)
                and np.isfinite(r).all()
                and (r[:, :2] >= 0).all()
                and (r[:, :2] <= 1.00001).all()
            )
            assert (
                r[:, 2].min() >= 0
                and r[:, 3].min() >= 1
                and r[:, 2:4].sum(1).max() <= 17100
            )
            vals[key] = 100 * np.column_stack(
                [r[:, :2], np.clip((10 - r[:, 2]) / r[:, 3], 0, 1)]
            )
    assert logs[0] == logs[1]
    stats = []
    for record in logs[0]:
        v = np.array(record["changes"])
        assert v.shape == (4,) and 0 <= v[0] <= 1 and np.abs(v).max() <= 1.000001
        stats.append([record["role"], *v])
        print("feature", record["role"], v.round(6))
    save(
        "affine-features",
        "side share_along cos_to_uniform cos_along_to_uniform cos_to_original",
        stats,
    )
    for key in ("recorded", "b1"):
        vals[key] = old[key]
    return vals, labels


def report():
    vals, labels = collect()
    table = []
    changes = []
    limits = {}
    for k, v in vals.items():
        table.append([k, *v.mean(0), *([""] if v.shape[1] == 2 else [])])
        print(k, v.mean(0).round(6))
        if k == "plane":
            continue
        diff = vals["plane"][:, : v.shape[1]] - v
        limits[k] = ci(cluster(diff, labels))[0]
        changes.append([k, diff[:, 0].mean(), *limits[k]])
    save("affine", "case mAP P100 source10", table)
    save("affine-vs", "reference delta low high", changes)
    for name, *x in changes:
        print("vs", name, np.round(x, 6))
    base, q, g, both = [vals[k] for k in ("uniform", "sketch", "photo", "plane")]
    sq = (q - base + both - g) / 2
    pg = (g - base + both - q) / 2
    np.testing.assert_allclose(sq - pg, q - g, rtol=0, atol=1e-10)
    np.testing.assert_allclose(sq + pg, both - base, rtol=0, atol=1e-10)
    w = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    details = []
    for k, d in (
        ("sketch", sq),
        ("photo", pg),
        ("difference", sq - pg),
        ("interaction", both - q - g + base),
    ):
        e = resample(d, labels, np.ones(len(labels)), w)
        details.append([k, e[0, 0], *interval(e, 4)[0]])
        print("effect", k, np.round(details[-1][1:], 6))
    save("affine-effects", "measure estimate low_bonf4 high_bonf4", details)
    kept = (
        vals["plane"][:, 0].mean() >= 71.39
        and min(limits[k][0] for k in ("fixed", "recorded", "uniform", "token", "oru"))
        > 0
    )
    print("keep", bool(kept))
    return bool(kept)


if __name__ == "__main__":
    report()
