"""Exact per-query decomposition and tests on held-out sources. Ext-1 only."""

import numpy as np

from experiments.ext1_visual_error_audit import support_ink_report as ink
from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.gap_report import save
from experiments.ext1_visual_error_audit.support_link import rho
from experiments.ext1_visual_error_audit.transfer_report import BASE, verify_order

ROLES = {"ends": ["global", "sketch"], "parts": ["direction", "orthogonal"]}


def collect():
    z, zm = load("zero")
    orig, _ = load("bilinear-transfer")
    sam, _ = load("support-sketch")
    split, _ = load("disjoint-patch")
    score = {}
    runs = []
    for group, keys in ROLES.items():
        r, m = load("direction-" + group)
        assert (
            m["gpu"] == "Tesla T4" and m["split"] == "sketchy_1" and m["group"] == group
        )
        assert (
            m["base_commit"] == BASE
            and m["branch"] == "research/paired-direction-audit"
        )
        assert m["seed"] == 42 and m["seen"] == 0 and m["coverage"] == zm["coverage"]
        assert m["inputs"] == zm["tensors"] and m["checkpoint"] == zm["checkpoint"]
        assert m["cache"]["input"] == zm["tensors"]["sketch"]
        assert m["self"] == [
            "support",
            "negative",
            "a",
            "rank_one_trace",
            "trace",
            "cosine",
        ]
        assert m["matched"] == ["count", "original", "change", "remainder", "total"]
        verify_order(z, r)
        runs.append(r["sketch_only"])
        for key in keys:
            v = r[key]
            if group == "ends":
                np.testing.assert_array_equal(v, orig[key])
            assert v.shape == (14179, 5) and np.isfinite(v).all()
            assert np.min(v[:, :2]) >= 0 and np.max(v[:, :2]) < 1.00001
            assert (
                np.min(v[:, 2]) >= 0
                and np.min(v[:, 3]) >= 1
                and np.max(v[:, 2:4].sum(1)) <= 17100
            )
            score[key] = 100 * np.column_stack(
                [
                    v[:, :2].astype(float),
                    np.clip((10.0 - v[:, 2].astype(float)) / v[:, 3], 0, 1),
                ]
            )
        if group == "ends":
            matches = r["matched"]
    np.testing.assert_array_equal(*runs)
    own = runs[0]
    assert own.shape == (14179, 6) and np.isfinite(own).all() and (own >= 0).all()
    assert own[:, 0].min() >= 1 and own[:, 0].max() <= 49.0001
    assert np.all(own[:, 3] <= own[:, 4] + 1e-8)
    np.testing.assert_allclose(
        own[:, 5] ** 2, own[:, 2] / own[:, 3], atol=1e-9, rtol=1e-9
    )
    cls, src, _, maps = ink.read()
    np.testing.assert_array_equal(matches[:, 0], sam["table"][:, 0, 0])
    np.testing.assert_allclose(
        matches[:, 4], matches[:, 1:4].sum(1), rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(matches[:, 4], maps[:, :, 2].sum(1), rtol=0, atol=1e-7)
    assert matches[:, 1].max() < 1e-12 and matches[:, 1].min() > -1e-4
    matched = 100.0 * (1 - sam["table"][:, 0, [6, 11]].astype(float))
    return (
        cls,
        src,
        split["fold"][src],
        zm["classes"],
        own,
        score,
        matches[:, 1:],
        matched,
    )


def resample(x, cls, w, counts):
    sums = np.zeros((25, x.shape[1]))
    np.add.at(sums, cls, x * w[:, None])
    mass = np.bincount(cls, weights=w)
    assert np.all(mass > 0)
    return (counts @ sums) / (counts @ mass)[:, None]


def interval(r, k):
    return np.quantile(r[1:], [0.025 / k, 1 - 0.025 / k], axis=0).T


def rows_of(r, names, k):
    bounds = interval(r, k)
    plain = interval(r, 1)
    return [[name, r[0, i], *plain[i], *bounds[i]] for i, name in enumerate(names)]


def proxy(own, wins, outcome, cls, src, fold, counts):
    x = np.column_stack([-own[:, 0], own[:, 1]])
    a = np.column_stack([x, wins, outcome])
    h = 25 * fold + cls
    wt = 1 / np.bincount(src)[src]
    np.testing.assert_allclose(np.bincount(h, wt), 50, atol=1e-8)
    block = np.zeros((50, 5))
    np.add.at(block, h, a * wt[:, None] / 50)
    block = block.reshape(2, 25, 5)
    pairs = [(0, 2), (0, 4), (1, 3), (1, 4)]
    pos = np.argsort(src)
    groups = np.split(pos, np.flatnonzero(np.diff(src[pos])) + 1)
    eligible = [idx for idx in groups if len(idx) > 1]
    value = []
    for idx in eligible:
        left, right = np.triu_indices(len(idx), 1)
        sign = np.sign(a[idx[left]] - a[idx[right]])
        value.append([(sign[:, i] * sign[:, j]).mean() for i, j in pairs])
    ids = np.array([cls[t[0]] for t in eligible])
    within = resample(np.array(value), ids, np.ones(len(ids)), counts)
    print(
        "sources",
        len(groups),
        len(eligible),
        "pairs",
        sum(len(k) * (len(k) - 1) // 2 for k in eligible),
    )
    rows = []
    for col, (i, j) in enumerate(pairs):
        first, second = [
            rho(block[t, :, i], block[1 - t, :, j], counts) for t in (0, 1)
        ]
        for tag, r in [("across", (first + second) / 2), ("within", within[:, col])]:
            assert np.isfinite(r).all()
            lo, hi = interval(r, 8)
            row = [
                ["concentration", "opposition"][i],
                "gain" if j == 4 else "matched",
                tag,
                r[0],
                lo,
                hi,
            ]
            print(*row[:3], np.round(row[3:], 5))
            rows.append(row)
    save(
        "direction-proxy", "signal target scope coefficient low_bonf8 high_bonf8", rows
    )
    return rows


def report():
    cls, src, fold, names, own, data, diff, wins = collect()
    count = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    print("self", own.mean(0).round(5), "zero opposition", np.mean(own[:, 1] == 0))
    effects = []
    for key, x in data.items():
        effects.append([key, *x.mean(0)])
        print(key, x.mean(0).round(6))
    save("direction", "matrix mAP P100 source10", effects)
    base, full, one, rest = [
        data[name][:, 0] for name in ("global", "sketch", "direction", "orthogonal")
    ]
    change = (one - base + full - rest) / 2
    residual = (rest - base + full - one) / 2
    np.testing.assert_allclose(change + residual, full - base, rtol=0, atol=1e-10)
    scores = np.column_stack(
        [change, residual, full - base, one - rest, full - one, one - base, rest - base]
    )
    vals = resample(scores, cls, np.ones(len(cls)), count)
    labels = [
        "direction_share",
        "orthogonal_share",
        "total",
        "direction_minus_orthogonal",
        "full_minus_direction",
        "direction_minus_base",
        "orthogonal_minus_base",
    ]
    ap = rows_of(vals, labels, 3)
    mu = 1 / np.bincount(src)[src]
    per_source = resample(
        np.column_stack([diff, diff[:, 1] - diff[:, 2]]), cls, mu, count
    )
    source = rows_of(
        per_source,
        [
            "orig_matched",
            "direction_matched",
            "orthogonal_matched",
            "all_matched",
            "matched_direction_minus_orthogonal",
        ],
        3,
    )
    for row in ap + source:
        print(row[0], np.round([row[1], *row[4:]], 8))
    save(
        "direction-effects",
        "metric estimate low high low_bonf3 high_bonf3",
        ap + source,
    )
    by = []
    for i, label in enumerate(names):
        ok = cls == i
        by.append(
            [
                label,
                ok.sum(),
                *scores[ok, :3].mean(0),
                *(np.average(diff[ok], axis=0, weights=mu[ok])),
            ]
        )
    save(
        "direction-classes",
        "label count direction_share residual_share total orig_matched direction_matched residual_matched all_matched",
        by,
    )
    proxy_rows = proxy(own, wins, full - base, cls, src, fold, count)
    return ap + source, proxy_rows


if __name__ == "__main__":
    report()
