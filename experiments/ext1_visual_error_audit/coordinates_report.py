"""Paired tests of the frozen coordinate system and a pooling-by-basis interaction."""

import hashlib

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    resample,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save


def read():
    z, ref = load("zero")
    old, _ = load("bilinear-base")
    verify_order(z, old)
    scores = {"native_moment": old["published_sketch"]}
    for key in ("hadamard", "haar"):
        a, m = load("coordinates-" + key)
        verify_order(z, a)
        assert m["gpu"] == "Tesla T4" and m["seen"] == 0 and m["seed"] == 42
        assert (
            m["role"] == key
            and m["branch"] == "research/frozen-coordinates-audit"
            and m["base_commit"] == BASE
        )
        assert (
            m["coverage"] == ref["coverage"]
            and m["inputs"] == ref["tensors"]
            and m["checkpoint"] == ref["checkpoint"]
        )
        assert m["cache"]["input"] == ref["tensors"]["sketch"] and m["columns"] == [
            "ap",
            "p100",
            "ahead",
            "tie",
            "source_score",
        ]
        u = a["basis"]
        assert u.shape == (512, 512) and u.dtype == np.float64
        assert hashlib.sha256(u.tobytes()).hexdigest() == m["basis_sha"]
        np.testing.assert_allclose(u.T @ u, np.eye(512), rtol=0, atol=1e-12)
        if key == "hadamard":
            h = np.ones((1, 1))
            for _ in range(9):
                h = np.block([[h, h], [h, -h]])
            np.testing.assert_allclose(h / np.sqrt(512), u, atol=1e-15, rtol=0)
        assert max(m["error"].values()) < 2e-5 and set(m["keys"]) == set(m["error"])
        for k in m["keys"]:
            scores["native_global" if k == "native_global" else key + "_" + k] = a[k]
        print(key, "error", max(m["error"].values()))
    assert len(scores) == 6
    return z["class_id"], scores


def report():
    cls, values = read()
    rows = []
    for k, a in values.items():
        assert a.shape == (len(cls), 5) and np.isfinite(a).all()
        assert (
            a[:, :2].min() >= 0
            and a[:, :2].max() <= 1.00001
            and a[:, 3].min() >= 1
            and a[:, 2].min() >= 0
        )
        assert a[:, 2:4].sum(1).max() <= 17100 and np.abs(a[:, 4]).max() < 1.00001
        x = a.astype(float)
        stats = 100 * np.column_stack(
            [x[:, :2], np.clip((10 - x[:, 2]) / x[:, 3], 0, 1)]
        )
        values[k] = stats[:, 0]
        rows.append([k, *stats.mean(0)])
        print(k, stats.mean(0).round(6))
    save("coordinates", "representation mAP P100 source10", rows)
    counts = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    out = []
    for k in ("hadamard", "haar"):
        local = values["native_moment"] - values[k + "_moment"]
        global_diff = values["native_global"] - values[k + "_global"]
        v = np.column_stack([local, global_diff, local - global_diff])
        b = resample(v, cls, np.ones(len(cls)), counts)
        bounds = interval(b, 4)
        for i, measure in enumerate(("moment", "global", "interaction")):
            print(k, measure, np.round([b[0, i], *bounds[i]], 6))
            out.append([k, measure, b[0, i], *bounds[i]])
    save(
        "coordinates-effects",
        "control measure native_minus_control low_bonf4 high_bonf4",
        out,
    )
    wins = [
        all(r[3] > 0 for r in out if r[1] == key) for key in ("moment", "interaction")
    ]
    print("support", wins)
    return wins


if __name__ == "__main__":
    report()
