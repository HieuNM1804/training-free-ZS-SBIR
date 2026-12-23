"""Paired validation of routed output-column normalization."""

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
    "base": ["fixed", "static"],
    "transfer": ["routed", "sketch", "photo"],
}
BRANCH = "research/routed-weight-norm"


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
    runs, score, meta_data = [], {}, {}
    for group, keys in CASES.items():
        a, m = load("routed-" + group)
        verify_order(z, a)
        assert m["seed"] == 42 and m["branch"] == BRANCH and m["base_commit"] == BASE
        assert m["coverage"] == hm["coverage"] == zm["coverage"] and m["seen"] == 0
        assert m["checkpoint"] == zm["checkpoint"] and m["pairs"] == [
            [
                k,
                "routed" if k == "sketch" else "fixed" if k == "photo" else k,
                "fixed" if k == "sketch" else "routed" if k == "photo" else k,
            ]
            for k in keys
        ]
        assert m["columns"] == ["ap", "p100", "ahead", "tie", "cosine"]
        for v, role in zip(m["inputs"], ("sketch", "photo"), strict=True):
            assert v["role"] == role and v["reference"] == zm["tensors"][role]
            assert v["cache"]["input"] == v["reference"] and v["err"] < 1e-10
            assert v["cache"]["source"] == sha(
                ROOT / "experiments/ext1_visual_error_audit/mvp/freeze.py"
            )
            assert v["n"] == (14179 if role == "sketch" else 17100)
            assert m["gpu"] == "Tesla T4" and m["stats"] == [
                "cv",
                "static_routed",
                "fixed_static",
                "fixed_routed",
            ]
            x = a[role + "_info"]
            assert (
                x.shape == (v["n"], 4)
                and np.isfinite(x).all()
                and np.min(x[:, 0]) >= 0
                and np.max(np.abs(x[:, 1:])) <= 1.00001
            )
            if role in meta_data:
                np.testing.assert_array_equal(x, meta_data[role])
            meta_data[role] = x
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
    desc = []
    for k, x in meta_data.items():
        print(k, x.mean(0).round(9))
        desc.append([k, *x.mean(0), *np.quantile(x[:, 0], [0.1, 0.5, 0.9])])
    save(
        "routed-features",
        "image cv static_routed fixed_static fixed_routed p10_cv median_cv p90_cv",
        desc,
    )
    score["recorded"] = 100 * hist["ap_p"].astype(float)
    score["b1"] = 100 * b["explicit_b1"][:, :2].astype(float)
    return score, z["class_id"]


def report():
    metrics, labels = collect()
    means = []
    for name, v in metrics.items():
        means.append([name, *v.mean(0), *([""] if v.shape[1] == 2 else [])])
        print(name, v.mean(0).round(6))
    save("routed", "method mAP P100 source10", means)
    contrasts = []
    low = {}
    tests = [("routed", key) for key in metrics if key != "routed"] + [
        (key, "fixed") for key in ("static", "sketch", "photo")
    ]
    for method, ref in tests:
        n = min(metrics[method].shape[1], metrics[ref].shape[1])
        delta = metrics[method][:, :n] - metrics[ref][:, :n]
        bounds = ci(cluster(delta, labels))
        lo = bounds[0, 0]
        if method == "routed":
            low[ref] = lo
        print(method, ref, round(delta[:, 0].mean(), 6), bounds[0].round(6))
        for j, metric in enumerate(["mAP", "P100", "source10"][:n]):
            contrasts.append([method, ref, metric, delta[:, j].mean(), *bounds[j]])
    save("routed-contrasts", "method reference metric delta low high", contrasts)
    keep = (
        metrics["routed"][:, 0].mean() >= 71.39
        and min(low[k] for k in ("fixed", "static", "recorded")) > 0
    )
    print("keep", keep)
    return keep


if __name__ == "__main__":
    report()
