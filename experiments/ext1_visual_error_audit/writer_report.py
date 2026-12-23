"""Paired validation of the only preselected visual memory and its controls."""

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
    "base": ["fixed", "basic", "linear"],
    "transfer": ["writer", "direct", "rotated"],
}
BRANCH = "research/writer-association"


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
        a, m = load("writer-" + group)
        verify_order(z, a)
        assert m["seed"] == 42 and m["branch"] == BRANCH and m["base_commit"] == BASE
        assert m["coverage"] == hm["coverage"] == zm["coverage"] and m["seen"] == 0
        assert m["checkpoint"] == zm["checkpoint"] and m["pairs"] == [
            [k] * 3 for k in keys
        ]
        assert m["columns"] == ["ap", "p100", "ahead", "tie", "cosine"]
        for v, role in zip(m["inputs"], ("sketch", "photo"), strict=True):
            assert v["role"] == role and v["reference"] == zm["tensors"][role]
            assert (
                v["shape"] == [3072, 512]
                and v["seed"] == 42
                and v["fallback"] == [0] * 6
            )
            assert (
                v["base_commit"] == BASE
                and v["branch"] == BRANCH
                and 1 <= v["effective"] <= 3072
            )
            assert v["plan"] == sha(DIR.parent / "writer-protocol.md")
            assert v["source"] == sha(
                ROOT / "experiments/ext1_visual_error_audit/mvp/writer.py"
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
    banks = runs[0][0]["banks"]
    assert len(set(banks)) == 3 and banks == runs[0][1]["banks"]
    print("effective entries", *[v["effective"] for v in runs[0]])
    score["recorded"] = 100 * hist["ap_p"].astype(float)
    score["b1"] = 100 * b["explicit_b1"][:, :2].astype(float)
    return score, z["class_id"]


def report():
    score, labels = collect()
    summary = []
    for k, v in score.items():
        print(k, v.mean(0).round(5))
        summary.append([k, *v.mean(0), *([""] if v.shape[1] == 2 else [])])
    save("writer", "method mAP P100 source10", summary)
    rows = []
    lower = {}
    for key, val in score.items():
        if key == "writer":
            continue
        n = val.shape[1]
        delta = score["writer"][:, :n] - val
        intervals = ci(cluster(delta, labels))
        lower[key] = intervals[0, 0]
        print(key, round(delta[:, 0].mean(), 5), intervals[0].round(5))
        for j, metric in enumerate(["mAP", "P100", "source10"][:n]):
            rows.append(["writer", key, metric, delta[:, j].mean(), *intervals[j]])
    save("writer-contrasts", "method reference metric delta low high", rows)
    primary = (
        score["writer"][:, 0].mean() >= 71.39
        and min(lower[k] for k in ("fixed", "recorded")) > 0
    )
    evidence = min(lower[k] for k in ("basic", "linear", "direct", "rotated")) > 0
    print("pass", primary, "mechanism", evidence)
    return primary and evidence


if __name__ == "__main__":
    report()
