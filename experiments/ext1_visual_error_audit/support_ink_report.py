"""Localize score-matched differences on each sketch and same-source controls."""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.gap_report import save
from experiments.ext1_visual_error_audit.support_report import BASE, per_class


def read():
    z, b = load("zero")
    reference, _ = load("support-sketch")
    row = reference["table"][:, 0].astype(float)
    count = len(row)
    delta = np.zeros((count, 49, 3))
    edge = np.zeros((count, 49))
    for j, part in enumerate(("even", "odd")):
        a, m = load("support-ink-" + part)
        assert (
            m["seen"] == 0
            and m["seed"] == 42
            and m["base_commit"] == BASE
            and m["part"] == part
        )
        assert (
            m["branch"] == "research/score-matched-patch-support"
            and m["gpu"] == "Tesla T4"
        )
        assert m["checkpoint"] == b["checkpoint"] and m["coverage"] == b["coverage"]
        assert (
            m["inputs"] == b["tensors"]
            and m["cache"]["input"] == b["tensors"]["sketch"]
        )
        assert m["border"] == 0.001 and m["columns"] == ["signed", "negative", "energy"]
        for k in ("source_id", "class_id", "photo_class"):
            np.testing.assert_array_equal(a[k], z[k])
        idx = a["index"]
        np.testing.assert_array_equal(
            idx, np.flatnonzero(np.arange(count) // 64 % 2 == j)
        )
        np.testing.assert_array_equal(a["matched"], row[idx, 0])
        delta[idx] = a["delta"]
        edge[idx] = a["edge"]
    np.testing.assert_allclose(delta[:, :, 0].sum(1), 0, atol=2e-6, rtol=0)
    np.testing.assert_allclose(
        delta[:, :, 1].sum(1), row[:, 9] - row[:, 10], atol=1e-7, rtol=0
    )
    assert (row[:, 0] > 0).all() and (edge * (1 - edge) == 0).all()
    print(
        "totals",
        count,
        int(row[:, 0].sum()),
        "residual",
        np.abs(delta[:, :, 0].sum(1)).max(),
        "flat",
        1 - edge.mean(),
    )
    return z["class_id"], z["source_id"], edge, delta


def group(x, key):
    _, idx, n = np.unique(key, return_counts=True, return_inverse=True)
    pooled = np.zeros((len(n), x.shape[1]))
    np.add.at(pooled, idx, x)
    return pooled[idx], n[idx]


def report():
    cls, src, edge, d = read()
    aligned = edge - edge.mean(1, keepdims=True)
    s, ns = group(aligned, src)
    c, nc = group(aligned, cls)
    eligible = ns > 1
    sibling = (s - aligned) / (ns[:, None] - 1).clip(min=1)
    other = (c - s) / (nc - ns)[:, None]
    assert (nc > ns).all()
    assert np.max(np.abs(sibling.sum(1))) < 1e-9 and np.max(np.abs(other.sum(1))) < 1e-9
    print("sibling eligible", eligible.sum(), len(np.unique(src[eligible])))
    masks = {
        "total": np.ones_like(edge),
        "ink": edge,
        "flat": 1 - edge,
        "centered_ink": aligned,
        "same_source": sibling,
        "different_source": other,
        "own_minus_same": aligned - sibling,
        "own_minus_different": aligned - other,
    }
    moments = {
        "signed": d[:, :, 0],
        "negative": d[:, :, 1],
        "energy": d[:, :, 2],
        "positive": d[:, :, 0] + d[:, :, 1],
    }
    draws = np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000) / 25
    out = []
    test = []
    for ref, m in masks.items():
        ok = (
            eligible
            if ref in ("same_source", "own_minus_same")
            else np.ones(len(cls), bool)
        )
        x = np.array([(v * m).sum(1) for v in moments.values()]).T
        for tag, w in [("source", 1 / ns), ("row", np.ones(len(cls)))]:
            t = per_class(x[ok], cls[ok], w[ok])
            np.testing.assert_allclose(t[:, 0] + t[:, 1], t[:, 3], atol=1e-12)
            mean = t.mean(0)
            ci = np.quantile(
                draws @ t, [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3], axis=0
            )
            for j, k in enumerate(moments):
                out.append(
                    [ref, tag, k, ok.sum(), mean[j], *ci[:, j], np.sum(t[:, j] > 0)]
                )
            if tag == "source":
                print(ref, mean.round(7))
                if ref == "own_minus_same":
                    for j, k in enumerate(list(moments)[:3]):
                        print("primary", k, np.r_[mean[j], ci[2:, j]].round(8))
                        if ci[2, j] * ci[3, j] > 0:
                            test.append((k, int(np.sign(mean[j]))))
    save(
        "support-ink",
        "region weight measure sketches mean low high low_bonf3 high_bonf3 classes_positive",
        out,
    )
    print("local", test)
    return test


if __name__ == "__main__":
    report()
