"""Nested contributions for a two-part group at a predeclared location."""

from itertools import permutations

import numpy as np

from experiments.ext1_visual_error_audit import broadcast_report
from experiments.ext1_visual_error_audit.details import DIR, ROOT, load, sha
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    resample,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save

BRANCH = broadcast_report.BRANCH
KEYS = [a + b + c for a in "01" for b in "CP" for c in "01"]
BIAS = [a + b + c for a in "BZ" for b in "01" for c in "01"]


def spec(group):
    assert group in ("cls", "bias")
    return (KEYS, "CP", 1) if group == "cls" else (BIAS, "BZ", 0)


def collect(group="cls"):
    keys, parts, _ = spec(group)
    z, zm = load("zero")
    ref, labels = broadcast_report.collect()
    _, bm = load("broadcast-base")
    np.testing.assert_array_equal(labels, z["class_id"])
    outcomes = {}
    inputs = []
    for split, role in (("transfer", "photo"), ("base", "sketch")):
        a, m = load(f"broadcast-{group}-" + split)
        verify_order(z, a)
        assert (
            m["branch"] == BRANCH and m["base_commit"] == BASE and m["group"] == split
        )
        assert m["seen"] == 0 and m["seed"] == 42 and m["gpu"] == "Tesla T4"
        assert m["coverage"] == zm["coverage"] and m["checkpoint"] == zm["checkpoint"]
        assert m["pairs"] == [
            [k, "111", k] if role == "photo" else [k, k, "111"] for k in keys
        ]
        assert m["columns"] == ["ap", "p100", "ahead", "tie", "cosine"]
        inputs.append(m["inputs"])
        for log, prev in zip(m["inputs"], bm["inputs"], strict=True):
            assert log["branch"] == BRANCH and log["base_commit"] == BASE
            assert (
                log["reference"] == prev["reference"]
                and log["original"] == prev["original"]
            )
            assert (
                log["n"] == prev["n"]
                and log["role"] == prev["role"]
                and log["prior"] == prev["sha256"]
            )
            assert log["source"] == sha(
                ROOT / f"experiments/ext1_visual_error_audit/mvp/broadcast_{group}.py"
            )
            assert log["plan"] == sha(DIR.parent / f"broadcast-{group}-protocol.md")
            assert log["errors"] == {"000": 0.0, "111": 0.0}
            assert len(log["changes"]) == 6 and np.isfinite(log["changes"]).all()
        for k in keys:
            scores = a[k].astype(float)
            assert (
                scores.shape == (14179, 5)
                and scores[:, :2].min() >= 0
                and scores[:, :2].max() <= 1.00001
            )
            assert (
                scores[:, 2].min() >= 0
                and scores[:, 3].min() >= 1
                and scores[:, 2:4].sum(1).max() <= 17100
            )
            outcomes[role + "_" + k] = 100 * np.column_stack(
                [scores[:, :2], np.clip((10.0 - scores[:, 2]) / scores[:, 3], 0, 1)]
            )
    assert inputs[0] == inputs[1]

    features = []
    for v in inputs[0]:
        x = np.array(v["changes"])
        assert (
            np.min(x[:2]) > 0
            and abs(x[2]) <= 1
            and abs(x[3] + x[4] - 1) < 1e-10
            and x[5] < 1e-5
        )
        features.append([v["role"], *x])
        print(v["role"], x.round(7))
    save(
        f"broadcast-{group}-features",
        f"role norm_{parts[0]} norm_{parts[1]} cosine projection_{parts[0]} projection_{parts[1]} error",
        features,
    )
    return outcomes | ref, labels


def nested(a, group="cls"):
    _, parts, pos = spec(group)
    first, second = parts
    one = np.zeros_like(a["000"])
    two = one.copy()
    for order in permutations(range(3)):
        bits = ["0"] * 3
        for j in order:
            if j == pos:
                states = [
                    "".join(bits[:pos] + [char] + bits[pos + 1 :])
                    for char in "0" + parts + "1"
                ]
                start, s, t, end = [a[k] for k in states]
                one += (s - start + end - t) / 12
                two += (t - start + end - s) / 12
                break
            bits[j] = "1"
    total = broadcast_report.shapley(a)["UGR"[pos]]
    np.testing.assert_allclose(one + two, total, rtol=0, atol=1e-11)
    alt = np.zeros_like(total)
    for left, right, wt in (("0", "0", 2), ("0", "1", 1), ("1", "0", 1), ("1", "1", 2)):
        if group == "cls":
            delta = a[left + "C" + right] - a[left + "P" + right]
        else:
            delta = a["B" + left + right] - a["Z" + left + right]
        alt += wt * delta / 6
    np.testing.assert_allclose(one - two, alt, rtol=0, atol=1e-11)
    return {first: one, second: two}


def report(group="cls"):
    keys, parts, _ = spec(group)
    out, labels = collect(group)
    rows = []
    effects = {}
    for side in ("sketch", "photo"):
        a = {k: out[side + "_" + k] for k in keys}
        for k, v in a.items():
            rows.append([side, k, *v.mean(0)])
        effects[side] = nested(
            {k: out[side + "_" + k] for k in keys + broadcast_report.KEYS}, group
        )
        print(side, "mAP", np.array([x[:, 0].mean() for x in a.values()]).round(5))
    save(f"broadcast-{group}", "side corner mAP P100 source10", rows)
    effects["difference"] = {
        k: effects["sketch"][k] - effects["photo"][k] for k in parts
    }
    w = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    table = []
    bounds = {}
    for side, dic in effects.items():
        for key, x in dic.items():
            r = resample(x, labels, np.ones(len(labels)), w)
            ci = interval(r, 6)
            bounds[side, key] = ci[0]
            print(side, key, r[0, 0].round(6), ci[0].round(6))
            for j, metric in enumerate(("mAP", "P100", "source10")):
                table.append([side, key, metric, r[0, j], *ci[j]])
    save(
        f"broadcast-{group}-effects",
        "side component metric estimate low_bonf6 high_bonf6",
        table,
    )
    if group == "bias":
        evidence = {
            k: (bool(bounds["sketch", k][0] > 0), bool(bounds["difference", k][0] > 0))
            for k in parts
        }
        print("sketch benefit and difference", evidence)
        return evidence
    evidence = {
        k: bool(bounds["photo", k][1] < 0 and bounds["difference", k][0] > 0)
        for k in parts
    }
    print("specific photo harm", evidence)
    return evidence


if __name__ == "__main__":
    import sys

    report(*sys.argv[1:])
