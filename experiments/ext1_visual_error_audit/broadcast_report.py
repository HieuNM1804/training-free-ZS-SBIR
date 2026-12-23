"""Attribute one-block direct writes to three sources, without proposing a new retrieval score."""

from itertools import permutations

import numpy as np

from experiments.ext1_visual_error_audit.details import (
    DIR,
    ROOT,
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
from experiments.ext1_visual_error_audit.paths_report import collect as prior

BRANCH = "research/broadcast-sources"
KEYS = [f"{i:03b}" for i in range(8)]


def collect():
    z, zm = load("zero")
    _, labels = prior()
    _, bm = load("paths-base")
    np.testing.assert_array_equal(labels, z["class_id"])
    outcomes = {}
    inputs = []
    for group, role in (("transfer", "photo"), ("base", "sketch")):
        a, m = load("broadcast-" + group)
        verify_order(z, a)
        assert (
            m["branch"] == BRANCH and m["base_commit"] == BASE and m["group"] == group
        )
        assert m["seen"] == 0 and m["seed"] == 42 and m["gpu"] == "Tesla T4"
        assert m["coverage"] == zm["coverage"] and m["checkpoint"] == zm["checkpoint"]
        assert m["pairs"] == [
            [k, "111", k] if role == "photo" else [k, k, "111"] for k in KEYS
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
                ROOT / "experiments/ext1_visual_error_audit/mvp/broadcast.py"
            )
            assert log["plan"] == sha(DIR.parent / "broadcast-protocol.md")
            assert log["errors"] == {"000": 0.0, "111": 0.0}
            assert len(log["changes"]) == 8 and np.isfinite(log["changes"]).all()
        endpoint, _ = load("paths-" + group)
        np.testing.assert_array_equal(a["111"], endpoint["11"])
        np.testing.assert_array_equal(a["000"], endpoint["01"])
        for k in KEYS:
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
        assert 0 <= x[0] <= 1 and 1 <= x[1] <= 50 and 0 <= x[2] <= 1
        assert 0 <= x[4] <= x[5] <= 1 and 1 <= x[6] <= 49
        features.append([v["role"], *x])
        print(v["role"], x.round(5))
    save(
        "broadcast-features",
        "role common_energy effective cls u_projection peak peak_max effective_no_cls g_relative",
        features,
    )
    return outcomes, labels


def shapley(a):
    order = list(permutations(range(3)))
    values = {k: np.zeros_like(a["000"]) for k in "UGR"}
    for o in order:
        bits = ["0"] * 3
        for i in o:
            x = a["".join(bits)]
            bits[i] = "1"
            y = a["".join(bits)]
            values["UGR"[i]] += (y - x) / len(order)
    np.testing.assert_allclose(
        sum(values.values()), a["111"] - a["000"], atol=1e-11, rtol=0
    )
    for i, key in enumerate("UGR"):
        b = "001" if i == 2 else "010" if i == 1 else "100"
        inv = lambda s: "".join("1" if ch == "0" else "0" for ch in s)
        others = [j for j in range(3) if j != i]
        result = (a[b] - a["000"] + a["111"] - a[inv(b)]) / 3
        for j in others:
            k = 1 << (2 - j)
            result += (a[f"{k + int(b, 2):03b}"] - a[f"{k:03b}"]) / 6
        np.testing.assert_allclose(result, values[key], atol=1e-11, rtol=0)
    return values


def report():
    out, labels = collect()
    rows = []
    effects = {}
    for side in ("sketch", "photo"):
        a = {k: out[side + "_" + k] for k in KEYS}
        for k, v in a.items():
            rows.append([side, k, *v.mean(0)])
        effects[side] = shapley(a)
        print(side, "mAP", np.array([x[:, 0].mean() for x in a.values()]).round(5))
    save("broadcast", "side corner mAP P100 source10", rows)
    effects["difference"] = {
        k: effects["sketch"][k] - effects["photo"][k] for k in "UGR"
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
            ci = interval(r, 9)
            bounds[side, key] = ci[0]
            print(side, key, r[0, 0].round(6), ci[0].round(6))
            for j, metric in enumerate(("mAP", "P100", "source10")):
                table.append([side, key, metric, r[0, j], *ci[j]])
    save(
        "broadcast-effects",
        "side component metric estimate low_bonf9 high_bonf9",
        table,
    )
    evidence = bounds["photo", "G"][1] < 0 and bounds["difference", "G"][0] > 0
    print("G hypothesis supported", bool(evidence))
    return bool(evidence)


if __name__ == "__main__":
    report()
