"""Cross-source geometry of six previously scored representations, without re-ranking."""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save

REFS = {
    "vectors": {
        "fixed": "routed-base",
        "static": "routed-base",
        "routed": "routed-transfer",
    },
    "matrices": {
        "global": "bilinear-transfer",
        "native_global": "coordinates-hadamard",
        "published_sketch": "bilinear-base",
    },
}


def collect():
    z, base = load("zero")
    split, _ = load("disjoint-patch")
    matrices = {}
    scores = {}
    by_query = {}
    for role, keys in REFS.items():
        a, m = load("crossed-" + role)
        verify_order(z, a)
        assert (
            m["branch"] == "research/crossed-class-distances"
            and m["base_commit"] == BASE
        )
        assert (
            m["seed"] == 42
            and m["gpu"] == "Tesla T4"
            and m["seen"] == 0
            and m["role"] == role
        )
        assert (
            m["inputs"] == base["tensors"]
            and m["coverage"] == base["coverage"]
            and m["checkpoint"] == base["checkpoint"]
        )
        assert list(keys) == m["keys"] and a["gram"].shape == (3, 100, 100)
        np.testing.assert_array_equal(a["fold"], split["fold"])
        assert a["source_score"].shape == (3, 14179)
        for i, (key, name) in enumerate(keys.items()):
            v, _ = load(name)
            verify_order(z, v)
            s = a["source_score"][i]
            r = v[key]
            by_query[key] = 100 * r[:, 0].astype(float)
            print(key, "max source discrepancy", round(abs(s - r[:, 4]).max(), 9))
            np.testing.assert_allclose(s, r[:, 4], rtol=0, atol=5e-6)
            gram = a["gram"][i]
            np.testing.assert_allclose(gram, gram.T, atol=1e-10, rtol=0)
            assert (
                np.linalg.eigvalsh(gram).min() >= -1e-10
                and gram.diagonal().max() <= 1.00001
            )
            matrices[key] = gram
            scores[key] = [
                100 * r[:, 0].astype(float).mean(),
                100 * r[:, 1].astype(float).mean(),
                100 * np.clip((10.0 - r[:, 2].astype(float)) / r[:, 3], 0, 1).mean(),
                (2 - 2 * s).mean(),
            ]
    np.testing.assert_allclose(
        matrices["native_global"][50:, 50:],
        matrices["published_sketch"][50:, 50:],
        atol=1e-10,
        rtol=0,
    )
    return matrices, scores, by_query, z["class_id"]


def geometry(gram, w):
    # The first two groups are sketch means, the next two are photo means.
    base = np.eye(100).reshape(4, 25, 100)
    sa, sb, pa, pb = base

    def mean_pairs(a, b):
        product = a @ gram @ b.T
        diag = product.diagonal()
        pair = (diag[None, :] + diag[:, None] - product - product.T) / 2
        np.testing.assert_allclose(pair.diagonal(), 0, rtol=0, atol=1e-12)
        numerator = ((w @ pair) * w).sum(1)
        divisor = w.sum(1) ** 2 - (w * w).sum(1)
        assert divisor.min() > 0
        return numerator / divisor

    s = mean_pairs(sa, sb)
    p = mean_pairs(pa, pb)
    d = mean_pairs(sa - pa, sb - pb)
    local = (mean_pairs(sa, pb) + mean_pairs(pa, sb)) / 2
    np.testing.assert_allclose((s + p - d) / 2, local, atol=1e-11, rtol=0)
    assert s.min() > 0 and p.min() > 0
    ratio = local / np.sqrt(s * p)
    drift = (((w @ ((sa - pa) @ gram @ (sb - pb).T)) * w).sum(1)) / w.sum(1) ** 2
    return np.column_stack([s, p, d, local, ratio, drift])


def report():
    g, scores, by_query, labels = collect()
    w = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    values = {k: geometry(gram, w) for k, gram in g.items()}
    full = []
    for key, v in values.items():
        full.append([key, *scores[key], *v[0]])
        print(key, np.round(full[-1][1:], 6))
    save(
        "crossed",
        "feature mAP P100 source10 source_distance S P D L alignment drift",
        full,
    )
    pairs = [
        ("static", "fixed"),
        ("routed", "static"),
        ("native_global", "global"),
        ("published_sketch", "native_global"),
    ]
    out = []
    context = []
    for name, ref in pairs:
        diff = by_query[name] - by_query[ref]
        # Context only, separate from the 12 pre-specified geometry tests.
        gain = w @ np.bincount(labels, weights=diff) / (w @ np.bincount(labels))
        np.testing.assert_allclose(
            gain[0], scores[name][0] - scores[ref][0], rtol=0, atol=1e-10
        )
        context.append(
            [
                name,
                ref,
                gain[0],
                *interval(gain, 1),
                int((np.bincount(labels, weights=diff) > 0).sum()),
            ]
        )
        delta = values[name] - values[ref]
        separability = delta[:, :2].mean(1)
        closing = -delta[:, 2] / 2
        np.testing.assert_allclose(
            separability + closing, delta[:, 3], rtol=0, atol=1e-11
        )
        x = np.column_stack([separability, closing, delta[:, 4]])
        ci = interval(x, 12)
        print(name, "vs", ref, "L", round(delta[0, 3], 6))
        for j, measure in enumerate(("separation", "gap_closing", "alignment")):
            out.append([name, ref, measure, x[0, j], *ci[j]])
            print(measure, np.round(out[-1][3:], 7))
    save(
        "crossed-contrasts",
        "feature reference measure estimate low_bonf12 high_bonf12",
        out,
    )
    save("crossed-ap", "feature reference delta low high classes_positive", context)
    return out


if __name__ == "__main__":
    report()
