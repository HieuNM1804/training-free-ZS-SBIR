"""Read exactly the locked DC comparisons, with class-paired bootstrap and decision rules."""

import numpy as np

from experiments.ext1_visual_error_audit.details import (
    DIR,
    ROOT,
    ci,
    cluster,
    load,
    sha,
)
from experiments.ext1_visual_error_audit.transfer_report import (
    BASE,
    IDENTITY,
    save,
    verify_order,
)

BRANCH = "research/selective-dc-readout"
PAIRS = {
    "base": [
        ["fixed", "fixed", "fixed"],
        ["centered", "centered", "fixed"],
        ["common", "common", "fixed"],
    ],
    "transfer": [
        ["sketch", "selective", "fixed"],
        ["photo", "fixed", "selective"],
        ["both", "selective", "selective"],
    ],
}


def collect():
    z, zm = load("zero")
    hist, hm = load("recorded")
    full, _ = load("full-source")
    verify_order(z, hist)
    verify_order(z, full, IDENTITY[1:])
    assert (zm["seen"], hm["seen"]) == (0, 4096) and zm["coverage"] == hm["coverage"]
    inputs, results = [], {}
    code = ROOT / "experiments/ext1_visual_error_audit/mvp"
    for group, pairs in PAIRS.items():
        a, m = load("dc-" + group)
        verify_order(z, a)
        assert (
            m["columns"] == ["ap", "p100", "ahead", "tie", "cosine"]
            and m["pairs"] == pairs
        )
        assert (
            m["group"] == group and m["branch"] == BRANCH and m["base_commit"] == BASE
        )
        assert m["coverage"] == zm["coverage"] and m["checkpoint"] == zm["checkpoint"]
        assert m["seed"] == 42 and m["seen"] == 0 and len(m["inputs"]) == 2
        for q, role in zip(m["inputs"], ("sketch", "photo"), strict=True):
            assert (
                q["role"] == role and q["branch"] == BRANCH and q["base_commit"] == BASE
            )
            assert q["reference"] == q["cache"]["input"] == zm["tensors"][role]
            assert q["plan"] == sha(DIR.parent / "dc-protocol.md") and q[
                "source"
            ] == sha(code / "dc.py")
            assert q["cache"]["source"] == sha(code / "freeze.py")
            assert q["fallback"] == [0] * 4 and q["worst"] < 1e-5 and 0 < q["gain"] < 1
            assert q["n"] == (14179 if role == "sketch" else 17100)
        inputs.append(m["inputs"])
        for name, _, _ in pairs:
            v = a[name].astype(float)
            assert v.shape == (14179, 5) and np.isfinite(v).all()
            assert v[:, :2].min() >= 0 and v[:, :2].max() <= 1.000001
            assert (
                v[:, 2].min() >= 0
                and v[:, 3].min() >= 1
                and v[:, 2:4].sum(1).max() <= 17100
            )
            assert np.array_equal(v[:, 2:4], np.rint(v[:, 2:4]))
            results[name] = v
    assert inputs[0] == inputs[1]
    np.testing.assert_array_equal(results["fixed"][:, :2], z["ap_p"])
    np.testing.assert_array_equal(results["fixed"][:, 2:4], full["zero"][:, :2])
    b, bm = load(
        ROOT / "docs/results/fixed-prefix-routing/results/explicit-sketchy_1.npz",
        "npz_sha256",
    )
    verify_order(z, b, IDENTITY[:3])
    assert all(
        bm["coverage"][role]["path_sha256"] == v for role, v in zm["coverage"].items()
    )
    results["recorded"] = hist["ap_p"].astype(float)
    results["b1"] = b["explicit_b1"][:, :2].astype(float)
    return results, z["class_id"]


def report():
    raw, labels = collect()
    assert np.array_equal(np.unique(labels), np.arange(25))
    metrics = {}
    means = []
    for name, v in raw.items():
        scores = 100 * v[:, :2]
        if v.shape[1] == 5:
            scores = np.column_stack(
                [scores, 100 * np.clip((10 - v[:, 2]) / v[:, 3], 0, 1)]
            )
        metrics[name] = scores
        means.append([name, *scores.mean(0), *([""] if scores.shape[1] == 2 else [])])
        print(name, scores.mean(0).round(5))
    save("dc", "method mAP P100 source10", means)
    tests = [
        ("sketch", t)
        for t in ("fixed", "recorded", "centered", "common", "photo", "both", "b1")
    ]
    tests.extend((name, "fixed") for name in ("centered", "common", "photo", "both"))
    rows, low = [], {}
    for x, y in tests:
        size = min(metrics[x].shape[1], metrics[y].shape[1])
        change = metrics[x][:, :size] - metrics[y][:, :size]
        bounds = ci(cluster(change, labels))
        if x == "sketch":
            low[y] = bounds[0, 0]
        print(x, y, round(change[:, 0].mean(), 4), bounds[0].round(4))
        for j, key in enumerate(("mAP", "P100", "source10")[:size]):
            rows.append([x, y, key, change[:, j].mean(), *bounds[j]])
    save("dc-contrasts", "method reference metric delta low high", rows)
    passes = (
        metrics["sketch"][:, 0].mean() >= 71.39
        and min(low[t] for t in ("fixed", "recorded")) > 0
    )
    print(
        "primary",
        "keep" if passes else "reject",
        "per head",
        min(low[t] for t in ("centered", "common")) > 0,
        "query only",
        min(low[t] for t in ("photo", "both")) > 0,
    )
    return passes


if __name__ == "__main__":
    report()
