"""Test whether the fixed response without image content tracks harmful gallery matches."""

import numpy as np

from experiments.ext1_visual_error_audit import response_report as first
from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save


def collect():
    z, m = load("zero")
    roles = {}
    for name in ("sketch", "photo"):
        a, meta = load("content-free-" + name)
        verify_order(z, a)
        assert (
            meta["role"] == name
            and meta["seed"] == 42
            and meta["gpu"] == "Tesla T4"
            and meta["seen"] == 0
        )
        assert (
            meta["branch"] == "research/content-free-response"
            and meta["base_commit"] == BASE
        )
        assert (
            meta["coverage"] == m["coverage"]
            and meta["inputs"] == m["tensors"]
            and meta["checkpoint"] == m["checkpoint"]
        )
        assert meta["columns"] == ["cost", "margin", "margin_on_b", "harm", "harm_on_b"]
        assert a["b"].shape == (512,) and abs(np.linalg.norm(a["b"]) - 1.0) < 1e-6
        assert a["align"].shape == ((14179,) if name == "sketch" else (17100,))
        roles[name] = a
    q, g = roles["sketch"], roles["photo"]
    np.testing.assert_array_equal(q["b"], g["b"])
    np.testing.assert_allclose(q["photo_check"], g["align"], rtol=0, atol=1e-10)
    ref, _ = load("burden-cost")
    axis, _ = load("axis-haar")
    np.testing.assert_allclose(
        q["attribution"][:, 0], ref["totals"][:, 0], rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        q["attribution"][:, [1, 3]], axis["values"][:, :, 0, 0], rtol=0, atol=1e-10
    )
    return q, g


def adjusted(labels, x, y, h):
    out = []
    length = []
    for k in range(25):
        pick = labels == k
        group = x[pick]
        ranks = np.column_stack([first.mid(group[:, j]) for j in (0, 2, 3)])
        a, b, c = np.floor(5 * ranks).astype(int).T
        bins = 25 * a + 5 * b + c
        vals = h[pick]
        costs = y[np.arange(25) != k][:, pick].mean(0)
        i, j = np.triu_indices(len(vals), 1)
        mask = bins[i] == bins[j]
        i, j = i[mask], j[mask]
        assert len(i) > 0
        length.append(len(i))
        out.append((np.sign(vals[i] - vals[j]) * np.sign(costs[i] - costs[j])).mean())
    return np.array(out), length


def excluded(q, count):
    raw, m = load("crossed-vectors")
    assert m["keys"][0] == "fixed"
    src = q["source_id"]
    t = 25 * raw["fold"][src] + q["class_id"]
    assert t.max() == 49
    bnorm = np.linalg.norm(q["b"])
    mean = np.bincount(t, q["align"] / np.bincount(src)[src] / 50) / bnorm
    parts = []
    for idx in (slice(0, 25), slice(25, 50)):
        gram = raw["gram"][0, idx, idx]
        dot = count @ mean[idx]
        # Remove every copy of the omitted class, including all repeated bootstrap draws.
        lin = count @ gram
        ss = (lin * count).sum(1)
        numerator = dot[:, None] - count * mean[idx]
        lengths = ss[:, None] - 2 * count * lin + count**2 * np.diag(gram)
        assert lengths.min() > 0
        each = numerator / np.sqrt(lengths)
        assert np.max(abs(each)) <= 1.00001
        for i in range(25):
            v = np.ones(25)
            v[i] = 0
            ref = (v @ mean[idx]) / np.sqrt(v @ gram @ v)
            np.testing.assert_allclose(each[0, i], ref, atol=1e-10)
        parts.append((each * count).sum(1) / 25)
    return np.column_stack(parts)


def report():
    q, g = collect()
    labels, x, y = first.collect()
    act = g["align"]
    counts = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    rows = []
    primary = None
    for cells in (10, 5, 1):
        by, p = first.analyze(
            labels, np.column_stack([act, x[:, 0], x[:, 2:]]), y, cells
        )
        out = counts @ by[:, 0] / 25
        rows.append([cells, int(p[:, 2].sum()), int(p[:, 3].sum()), *out[0]])
        print("paired", cells, np.round(out[0], 6))
        if cells == 10:
            primary = out
    save(
        "content-free-pairs",
        "bins photos pairs negative positive sum first second",
        rows,
    )
    control, length = adjusted(labels, x, y, act)
    print("adjusted pairs", sum(length))
    cosine = excluded(q, counts)
    print("cosine", cosine[0], "means", q["align"].mean(), act.mean())
    contrast = np.zeros((25, 4))
    np.add.at(contrast, q["class_id"], q["attribution"][:, 1:])
    r = counts @ contrast
    assert r[:, [0, 2]].min() > 0
    class_share = r[:, 1] / r[:, 0]
    harm_share = r[:, 3] / r[:, 2]
    print("shares", class_share[0], harm_share[0])
    arr = np.column_stack(
        [
            primary[:, :3],
            counts @ control / 25,
            cosine.mean(1),
            harm_share - class_share,
        ]
    )
    bounds = interval(arr, 6)
    names = ["negative", "positive", "sum", "adjusted", "cosine", "excess"]
    tests = []
    for j, k in enumerate(names):
        tests.append([k, arr[0, j], *bounds[j]])
        print(k, np.round(tests[-1][1:], 6))
    save("content-free-tests", "measure estimate low_bonf6 high_bonf6", tests)
    save(
        "content-free-means",
        "sketch photo cos_A cos_B margin_share harm_share adjusted_pairs",
        [
            [
                q["align"].mean(),
                act.mean(),
                *cosine[0],
                class_share[0],
                harm_share[0],
                sum(length),
            ]
        ],
    )
    passed = bool(
        primary[0, 0] >= 0.1
        and primary[0, 3:].min() > 0
        and cosine[0].min() > 0
        and (bounds[[0, 2, 3, 4, 5], 0] > 0).all()
    )
    print("qualified", passed)
    return passed


if __name__ == "__main__":
    report()
