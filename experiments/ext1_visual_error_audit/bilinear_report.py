"""Paired evaluation of the locked asymmetry and the B-CNN normalization controls."""

import numpy as np

from experiments.ext1_visual_error_audit.details import (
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

CASES = {
    "transfer": ["sketch", "photo", "global", "fixed"],
    "base": ["symmetric", "published", "published_sketch"],
}
BRANCH = "research/sketch-bilinear-evidence"


def collect():
    z, zm = load("zero")
    hist, hm = load("recorded")
    full, _ = load("full-source")
    verify_order(z, hist)
    verify_order(z, full, IDENTITY[1:])
    assert (zm["seen"], hm["seen"]) == (0, 4096)
    b, bm = load(
        ROOT / "docs/results/fixed-prefix-routing/results/explicit-sketchy_1.npz",
        "npz_sha256",
    )
    verify_order(z, b, IDENTITY[:3])
    assert all(bm["coverage"][k]["path_sha256"] == h for k, h in zm["coverage"].items())
    runs, score = [], {}
    for group, keys in CASES.items():
        a, m = load("bilinear-" + group)
        verify_order(z, a)
        assert m["seed"] == 42 and m["branch"] == BRANCH and m["base_commit"] == BASE
        assert m["coverage"] == hm["coverage"] == zm["coverage"] and m["seen"] == 0
        assert (
            m["keys"] == keys
            and m["checkpoint"] == zm["checkpoint"]
            and m["gpu"] == "Tesla T4"
        )
        assert m["columns"] == ["ap", "p100", "ahead", "tie", "source_score"]
        assert set(m["elapsed"]) == set(m["validation"]) == set(keys)
        assert max(m["validation"].values()) < 2e-5 and min(m["elapsed"].values()) > 0
        for role, v in m["inputs"].items():
            assert v["source"] == sha(
                ROOT / "experiments/ext1_visual_error_audit/mvp/freeze.py"
            )
            assert (
                v["input"] == zm["tensors"][role]
                and v["checkpoint"] == zm["checkpoint"]
            )
        print(
            group,
            "peak MiB",
            round(m["peak_mib"], 2),
            "max error",
            max(m["validation"].values()),
        )
        runs.append(m["inputs"])
        for k in keys:
            v = a[k].astype(float)
            assert v.shape == (14179, 5) and np.isfinite(v).all()
            assert (
                v[:, :2].min() >= 0
                and v[:, :2].max() < 1.00001
                and abs(v[:, 4]).max() < 1.00001
            )
            assert (
                v[:, 2].min() >= 0
                and v[:, 3].min() >= 1
                and v[:, 2:4].sum(1).max() <= 17100
            )
            assert np.array_equal(np.rint(v[:, 2:4]), v[:, 2:4])
            if k == "fixed":
                np.testing.assert_array_equal(v[:, :2], z["ap_p"])
                np.testing.assert_array_equal(v[:, 2:4], full["zero"][:, :2])
            score[k] = 100 * np.column_stack(
                [v[:, :2], np.clip((10 - v[:, 2]) / v[:, 3], 0, 1)]
            )
    assert runs[0] == runs[1]
    score["recorded"] = 100 * hist["ap_p"].astype(float)
    score["b1"] = 100 * b["explicit_b1"][:, :2].astype(float)
    return score, z["class_id"]


def report():
    metrics, labels = collect()
    means = []
    for name, v in metrics.items():
        means.append([name, *v.mean(0), *([""] if v.shape[1] == 2 else [])])
        print(name, v.mean(0).round(6))
    save("bilinear", "method mAP P100 source10", means)
    contrasts = []
    low = {}
    tests = [("sketch", k) for k in metrics if k != "sketch"] + [
        ("published_sketch", "published"),
        ("symmetric", "published"),
        ("global", "fixed"),
        # Descriptive comparisons for the published normalization control only.
        ("published_sketch", "fixed"),
        ("published_sketch", "recorded"),
        ("published_sketch", "b1"),
    ]
    for method, ref in tests:
        n = min(metrics[method].shape[1], metrics[ref].shape[1])
        delta = metrics[method][:, :n] - metrics[ref][:, :n]
        bounds = ci(cluster(delta, labels))
        lo = bounds[0, 0]
        if method == "sketch":
            low[ref] = lo
        print(method, ref, round(delta[:, 0].mean(), 6), bounds[0].round(6))
        for j, metric in enumerate(["mAP", "P100", "source10"][:n]):
            contrasts.append([method, ref, metric, delta[:, j].mean(), *bounds[j]])
    save("bilinear-contrasts", "method reference metric delta low high", contrasts)
    keep = (
        metrics["sketch"][:, 0].mean() >= 71.39
        and min(
            low[k] for k in ("fixed", "recorded", "global", "symmetric", "published")
        )
        > 0
        and metrics["sketch"][:, 0].mean() > metrics["photo"][:, 0].mean()
    )
    print("keep", keep)
    return keep


if __name__ == "__main__":
    report()
