"""Verify and summarize the two predeclared Ext-1 transfers on CPU."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit.details import (
    DIR,
    ROOT,
    ci,
    cluster,
    load,
    sha,
)

BASE = "e04f01ef40504c31c564b8cfdf6853175ac83488"
IDENTITY = ("query_index", "source_id", "class_id", "photo_class")


def verify_order(ref, data, keys=IDENTITY):
    for key in keys:
        np.testing.assert_array_equal(data[key], ref[key])


def collect(tag, branch, controls, alternatives):
    z, zm = load("zero")
    hist, hm = load("recorded")
    full, _ = load("full-source")
    verify_order(z, hist)
    verify_order(z, full, IDENTITY[1:])
    assert hm["seen"] == 4096 and zm["seen"] == 0
    assert zm["coverage"] == hm["coverage"]
    assert len(z["photo_class"]) == 17100 and len(z["class_id"]) == 14179
    np.testing.assert_array_equal(z["photo_class"][z["source_id"]], z["class_id"])
    results = {}
    inputs = []
    for group, names in (("base", controls), ("transfer", alternatives)):
        a, m = load(tag + "-" + group)
        verify_order(z, a)
        assert (m["base_commit"], m["branch"], m["seed"], m["seen"]) == (
            BASE,
            branch,
            42,
            0,
        )
        assert m["columns"] == ["ap", "p100", "ahead", "tie", "cosine"]
        assert m["group"] == group and m["coverage"] == zm["coverage"]
        assert m["checkpoint"] == zm["checkpoint"] and len(m["inputs"]) == 2
        for q, role in zip(m["inputs"], ("sketch", "photo")):
            assert q["role"] == role and q["n"] == (
                14179 if role == "sketch" else 17100
            )
            assert q["reference"] == zm["tensors"][role] and q["base_commit"] == BASE
            assert q["branch"] == branch and q["plan"] == sha(
                DIR.parent / f"{tag}-protocol.md"
            )
            code = ROOT / "experiments/ext1_visual_error_audit/mvp"
            assert q["source"] == sha(code / (tag + ".py"))
            if tag == "csa":
                assert len(q["errors"]) == 6 and max(q["errors"]) < 2e-5
            else:
                assert tag == "gmp" and q["worst"] < 1e-5 and q["residual"] < 1e-7
                assert q["cache"]["input"] == q["reference"]
                assert q["cache"]["source"] == sha(code / "freeze.py")
        inputs.append(m["inputs"])
        for name in names:
            v = a[name].astype(float)
            assert v.shape == (14179, 5) and np.isfinite(v).all()
            assert np.all((0 <= v[:, :2]) & (v[:, :2] <= 1.000001))
            assert np.all((v[:, 2] >= 0) & (v[:, 3] >= 1) & (v[:, 2:4].sum(1) <= 17100))
            assert (
                np.all(v[:, 2:4] == np.rint(v[:, 2:4]))
                and abs(v[:, 4]).max() <= 1.00001
            )
            results[name] = v
    assert inputs[0] == inputs[1]
    np.testing.assert_array_equal(results["fixed"][:, :2], z["ap_p"])
    np.testing.assert_array_equal(results["fixed"][:, 2:4], full["zero"][:, :2])
    if tag == "csa":
        cls, _ = load("distinction-cls")
        verify_order(z, cls, IDENTITY[1:3])
        np.testing.assert_allclose(
            results["native"][:, 4], cls["last"][1, :, 3], rtol=0, atol=1e-6
        )
    b, bm = load(
        ROOT / "docs/results/fixed-prefix-routing/results/explicit-sketchy_1.npz",
        "npz_sha256",
    )
    verify_order(z, b, IDENTITY[:3])
    assert all(
        bm["coverage"][role]["path_sha256"] == h for role, h in zm["coverage"].items()
    )
    results["recorded"] = hist["ap_p"].astype(float)
    results["b1"] = b["explicit_b1"][:, :2].astype(float)
    return results, z["class_id"]


def save(name, header, rows):
    with (DIR.parent / (name + ".csv")).open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(header.split())
        for row in rows:
            writer.writerow(
                [f"{x:.8f}" if isinstance(x, (np.floating, float)) else x for x in row]
            )


def summarize(tag, raw, labels, candidate, controls, tests):
    assert np.array_equal(np.unique(labels), np.arange(25))
    estimates = {}
    rows = []
    for name, v in raw.items():
        m = v[:, :2]
        if v.shape[1] == 5:
            m = np.column_stack((m, np.clip((10 - v[:, 2]) / v[:, 3], 0, 1)))
        estimates[name] = 100 * m
        rows.append(
            [name, *estimates[name].mean(0), *([""] if m.shape[1] == 2 else [])]
        )
        print(name, estimates[name].mean(0).round(5))
    save(tag, "method mAP P100 source10", rows)
    criteria = ("fixed", "recorded", *controls)
    assert len(controls) == 2 and set(controls) == (
        {"csa11", "csa11_half"} if tag == "csa" else {"uniform", "rhs"}
    )
    tests = list(tests) + [(candidate, name) for name in (*criteria, "b1")]
    contrasts, lows = [], {}
    for x, y in tests:
        n = min(estimates[x].shape[1], estimates[y].shape[1])
        diff = estimates[x][:, :n] - estimates[y][:, :n]
        stats = np.column_stack([diff.mean(0), ci(cluster(diff, labels))])
        if x == candidate:
            lows[y] = stats[0, 1]
        print(x, y, stats[0].round(5))
        for key, triple in zip(("mAP", "P100", "source10"), stats):
            contrasts.append([x, y, key, *triple])
    save(tag + "-contrasts", "method reference metric delta low high", contrasts)
    passed = estimates[candidate][:, 0].mean() >= 71.39 and all(
        lows[k] > 0 for k in criteria
    )
    print("decision", "keep" if passed else "reject")
    return passed
