"""Paired tests of message attenuation and its within-image variation."""

import numpy as np

from experiments.ext1_visual_error_audit import repel_report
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

BRANCH = "research/cls-attention-mass"
CASES = {
    "base": [
        ["image", "image", "image"],
        ["position", "position", "position"],
        ["head", "head", "head"],
        ["fixed", "fixed", "fixed"],
    ],
    "transfer": [
        ["sketch", "zero", "image"],
        ["photo", "image", "zero"],
        ["mask", "mask", "mask"],
        ["zero", "zero", "zero"],
    ],
}


def collect():
    z, zm = load("zero")
    previous, labels = repel_report.collect()
    _, prev = load("repel-base")
    vals = {}
    logs = []
    for group, cases in CASES.items():
        a, m = load("mass-" + group)
        verify_order(z, a)
        assert (
            m["branch"] == BRANCH and m["group"] == group and m["base_commit"] == BASE
        )
        assert (
            m["seed"] == 42
            and m["seen"] == 0
            and m["gpu"] == "Tesla T4"
            and m["split"] == "sketchy_1"
        )
        assert m["coverage"] == zm["coverage"] and m["checkpoint"] == zm["checkpoint"]
        assert m["pairs"] == cases and m["columns"] == [
            "ap",
            "p100",
            "ahead",
            "tie",
            "cosine",
        ]
        logs.append(m["inputs"])
        for meta, before in zip(m["inputs"], prev["inputs"], strict=True):
            assert meta["base_commit"] == BASE and meta["branch"] == BRANCH
            assert meta["prior"] == before["sha256"] and all(
                meta[k] == before[k] for k in ("original", "reference", "role", "n")
            )
            assert meta["errors"] == {"fixed": 0.0, "zero": 0.0, "mask": 0.0}
            assert meta["source"] == sha(
                ROOT / "experiments/ext1_visual_error_audit/mvp/mass.py"
            )
            assert meta["plan"] == sha(DIR.parent / "mass-protocol.md")
        for key, _, _ in cases:
            r = a[key].astype(float)
            assert (
                r.shape == (14179, 5)
                and np.isfinite(r).all()
                and (r[:, :2] >= 0).all()
                and (r[:, :2] <= 1.00001).all()
            )
            assert (
                r[:, 2].min() >= 0
                and r[:, 3].min() >= 1
                and r[:, 2:4].sum(1).max() <= 17100
            )
            vals[key] = 100 * np.column_stack(
                [r[:, :2], np.clip((10 - r[:, 2]) / r[:, 3], 0, 1)]
            )
    assert logs[0] == logs[1]

    for k, batch, past in (
        ("fixed", "base", "base"),
        ("mask", "transfer", "base"),
        ("zero", "transfer", "transfer"),
    ):
        np.testing.assert_array_equal(vals[k], previous[k])
        x, _ = load("mass-" + batch)
        y, _ = load("repel-" + past)
        np.testing.assert_array_equal(x[k], y[k])
    records = []
    for record in logs[0]:
        v = np.array(record["changes"])
        assert len(v) == 6 and np.min(v) >= 0 and v[0] <= 1
        np.testing.assert_allclose(v[2], v[3:].sum(), rtol=0, atol=1e-12)
        sd = np.sqrt(v[1] - v[0] ** 2)
        records.append(
            [record["role"], v[0], sd, v[2], *v[3:], *list(100 * v[3:] / v[2])]
        )
        print(record["role"], np.round(records[-1][1:], 6))
    save(
        "mass-variance",
        "side average image_sd within position head remainder pct_position pct_head pct_remainder",
        records,
    )
    return vals, labels


def report():
    vals, labels = collect()
    table = []
    for k, v in vals.items():
        table.append([k, *v.mean(0)])
        print(k, v.mean(0).round(6))
    save("mass", "case mAP P100 source10", table)
    b, i, p, h, f, q, g = [
        vals[k]
        for k in ("mask", "image", "position", "head", "zero", "sketch", "photo")
    ]
    position = (p - i + f - h) / 2
    head = (h - i + f - p) / 2
    sketch = (q - i + f - g) / 2
    photo = (g - i + f - q) / 2
    np.testing.assert_allclose(position + head, f - i, atol=1e-10, rtol=0)
    np.testing.assert_allclose(sketch + photo, f - i, atol=1e-10, rtol=0)
    w = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    groups = [
        {
            "total": f - b,
            "image": i - b,
            "structure": f - i,
            "position": position,
            "head": head,
            "interaction": f - p - h + i,
        },
        {
            "sketch": sketch,
            "photo": photo,
            "difference": sketch - photo,
            "interaction": f - q - g + i,
        },
    ]
    results = {}
    for k, set_ in zip(("scope", "side"), groups, strict=True):
        details = []
        for key, d in set_.items():
            e = resample(d, labels, np.ones(len(labels)), w)
            details.append([key, e[0, 0], *interval(e, len(set_))[0]])
            print(k, key, np.round(details[-1][1:], 6))
            results[k, key] = details[-1][2]
        save("mass-" + k, "measure estimate low_bonf high_bonf", details)
    passed = [
        k
        for k in ("position", "head")
        if min(results["scope", "structure"], results["scope", k]) > 0
    ]
    print("pursue", passed)
    return passed


if __name__ == "__main__":
    report()
