"""Paired endpoint tests for the last MLP paths with unchanged query weighting."""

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

BRANCH = "research/penultimate-key-value"
PAIRS = {
    "base": [["00", "00", "00"], ["10", "10", "10"], ["11", "11", "11"]],
    "transfer": [["01", "01", "01"], ["sketch", "01", "11"], ["photo", "11", "01"]],
}


def collect():
    z, zm = load("zero")
    hist, hm = load("recorded")
    before, bm = load("transition-natural")
    verify_order(z, hist)
    verify_order(z, before, IDENTITY[1:])
    assert hm["seen"] == 4096 and zm["seen"] == bm["seen"] == 0
    assert hm["coverage"] == zm["coverage"]
    assert bm["columns"] == [
        "ap",
        "p100",
        "ahead",
        "tie",
        "ahead_same",
        "tie_same",
        "cosine",
    ]
    inputs = []
    results = {}
    for group, pairs in PAIRS.items():
        a, m = load("kv-" + group)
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
        for q, origin, role in zip(
            m["inputs"], bm["inputs"], ("sketch", "photo"), strict=True
        ):
            assert (
                q["role"] == role and q["branch"] == BRANCH and q["base_commit"] == BASE
            )
            assert q["reference"] == zm["tensors"][role] and q["original"] == origin
            assert q["plan"] == sha(DIR.parent / "kv-protocol.md")
            assert q["source"] == sha(
                ROOT / "experiments/ext1_visual_error_audit/mvp/kv.py"
            )
            assert q["n"] == (14179 if role == "sketch" else 17100)
            assert q["errors"] == {"00": 0.0, "11": 0.0}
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
    np.testing.assert_array_equal(results["11"][:, :2], z["ap_p"])
    for k, col in (("00", "post_attention"), ("11", "exit")):
        np.testing.assert_array_equal(results[k], before[col][:, [0, 1, 2, 3, 6]])
    b, bmeta = load(
        ROOT / "docs/results/fixed-prefix-routing/results/explicit-sketchy_1.npz",
        "npz_sha256",
    )
    verify_order(z, b, IDENTITY[:3])
    assert all(
        bmeta["coverage"][role]["path_sha256"] == v
        for role, v in zm["coverage"].items()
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
    save("kv", "corner mAP P100 source10", means)
    old, key, value, final = (metrics[k] for k in ("00", "10", "01", "11"))
    d_key = ((key - old) + (final - value)) / 2
    d_value = ((value - old) + (final - key)) / 2
    np.testing.assert_allclose(d_key + d_value, final - old, rtol=0, atol=1e-12)
    comparisons = {
        "key": d_key,
        "value": d_value,
        "interaction": final - key - value + old,
        "net": final - old,
        "key_after_value": final - value,
        "key_before_value": key - old,
        "value_after_key": final - key,
        "value_before_key": value - old,
        "01_vs_11": value - final,
        "sketch_vs_11": metrics["sketch"] - final,
        "photo_vs_11": metrics["photo"] - final,
        "01_vs_10": value - key,
        "01_vs_recorded": value[:, :2] - metrics["recorded"],
        "01_vs_b1": value[:, :2] - metrics["b1"],
    }
    rows, bounds = [], {}
    for name, change in comparisons.items():
        stats = ci(cluster(change, labels))
        bounds[name] = stats[0]
        print(name, round(change[:, 0].mean(), 5), stats[0].round(5))
        for j, metric in enumerate(("mAP", "P100", "source10")[: change.shape[1]]):
            rows.append([name, metric, change[:, j].mean(), *stats[j]])
    save("kv-contrasts", "contrast metric delta low high", rows)
    passed = (
        value[:, 0].mean() >= 71.39
        and min(bounds[k][0] for k in ("01_vs_11", "01_vs_recorded")) > 0
    )
    mechanism = bounds["key"][1] < 0 and bounds["value"][0] > 0
    print(
        "primary",
        "keep" if passed else "reject",
        "key_negative_value_positive",
        mechanism,
    )
    return passed and mechanism


if __name__ == "__main__":
    report()
