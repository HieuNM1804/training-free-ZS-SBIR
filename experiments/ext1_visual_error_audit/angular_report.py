"""Paired validation of the angular expectation and convergence controls."""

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

CASES = {
    "base": ["fixed", "linear", "half"],
    "transfer": ["angular", "sketch", "photo"],
}
BRANCH = "research/angular-categorical-read"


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
        a, m = load("angular-" + group)
        verify_order(z, a)
        assert m["seed"] == 42 and m["branch"] == BRANCH and m["base_commit"] == BASE
        assert m["coverage"] == hm["coverage"] == zm["coverage"] and m["seen"] == 0
        assert m["checkpoint"] == zm["checkpoint"] and m["pairs"] == [
            [
                k,
                "angular" if k == "sketch" else "fixed" if k == "photo" else k,
                "fixed" if k == "sketch" else "angular" if k == "photo" else k,
            ]
            for k in keys
        ]
        assert m["columns"] == ["ap", "p100", "ahead", "tie", "cosine"]
        for v, role in zip(m["inputs"], ("sketch", "photo"), strict=True):
            assert v["role"] == role and v["reference"] == zm["tensors"][role]
            assert v["count"] == 4096 and v["seed"] == 42 and v["fallback"] == [0] * 4
            assert (
                v["base_commit"] == BASE and v["branch"] == BRANCH and v["worst"] < 2e-6
            )
            assert v["cache"]["input"] == v["reference"]
            assert v["cache"]["source"] == sha(
                ROOT / "experiments/ext1_visual_error_audit/mvp/freeze.py"
            )
            assert v["plan"] == sha(DIR.parent / "angular-protocol.md")
            assert v["source"] == sha(
                ROOT / "experiments/ext1_visual_error_audit/mvp/angular.py"
            )
            assert v["n"] == (14179 if role == "sketch" else 17100)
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
    assert len(runs[0][0]["nodes"]) == 64 and runs[0][0]["nodes"] == runs[0][1]["nodes"]
    for v in runs[0]:
        print(v["role"], v["mean"])
    score["recorded"] = 100 * hist["ap_p"].astype(float)
    score["b1"] = 100 * b["explicit_b1"][:, :2].astype(float)
    return score, z["class_id"]


def report():
    metrics, labels = collect()
    means = []
    for name, v in metrics.items():
        means.append([name, *v.mean(0), *([""] if v.shape[1] == 2 else [])])
        print(name, v.mean(0).round(6))
    save("angular", "method mAP P100 source10", means)
    contrasts = []
    low = {}
    tests = [("angular", key) for key in metrics if key != "angular"] + [
        (key, "fixed") for key in ("linear", "sketch", "photo")
    ]
    for method, ref in tests:
        n = min(metrics[method].shape[1], metrics[ref].shape[1])
        delta = metrics[method][:, :n] - metrics[ref][:, :n]
        bounds = ci(cluster(delta, labels))
        lo = bounds[0, 0]
        if method == "angular":
            low[ref] = lo
        print(method, ref, round(delta[:, 0].mean(), 6), bounds[0].round(6))
        for j, metric in enumerate(["mAP", "P100", "source10"][:n]):
            contrasts.append([method, ref, metric, delta[:, j].mean(), *bounds[j]])
    save("angular-contrasts", "method reference metric delta low high", contrasts)
    errors = [
        abs((metrics[x][:, 0] - metrics[y][:, 0]).mean())
        for x, y in (("fixed", "linear"), ("angular", "half"))
    ]
    ok = max(errors) < 0.10
    keep = (
        ok
        and metrics["angular"][:, 0].mean() >= 71.39
        and min(low[x] for x in ("fixed", "recorded", "linear")) > 0
    )
    print("numerics", ok, "keep", keep)
    return keep


if __name__ == "__main__":
    report()
