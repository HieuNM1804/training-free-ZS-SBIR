"""Held-out source attribution. All gallery-level operations happen after ranking."""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.gap_report import save


def top10(v):
    n = v.shape[-1]
    count = n / 10
    rank = int(np.ceil(count)) - 1
    threshold = np.partition(-v, rank, axis=-1)[..., rank, None]
    above = -v < threshold
    at = -v == threshold
    w = above + (count - above.sum(-1, keepdims=True)) * at / at.sum(-1, keepdims=True)
    np.testing.assert_allclose(w.sum(-1), count, rtol=0, atol=1e-8)
    assert 0 <= w.min() and w.max() <= 1 + 1e-12
    return w


def check():
    a, m = load("burden-cost")
    b, bm = load("burden-quality")
    z, zm = load("zero")
    split, _ = load("disjoint-patch")
    expected, _ = load("loss-change")
    for k in ("class_id", "source_id", "photo_class"):
        np.testing.assert_array_equal(a[k], z[k])
    for manifest in [m, bm]:
        assert manifest["seen"] == 0 and manifest["seed"] == 42
        assert manifest["branch"] == "research/paired-photo-burden"
        assert manifest["base_commit"] == "e04f01ef40504c31c564b8cfdf6853175ac83488"
        assert (
            manifest["coverage"] == zm["coverage"]
            and manifest["checkpoint"] == zm["checkpoint"]
        )
    assert (
        m["inputs"] == zm["tensors"] and bm["inputs"]["input"] == zm["tensors"]["photo"]
    )
    assert m["columns"] == ["loss", "inversions"] and bm["columns"] == [
        "norm",
        "agreement",
        "second",
    ]
    q = b["quality"]
    assert q.shape == (17100, 3) and q.min() > 0 and q[:, 1].max() <= 1.00001
    np.testing.assert_allclose(q[:, 0] / np.sqrt(q[:, 2]), q[:, 1], atol=1e-10)
    np.testing.assert_array_equal(a["fold"], split["fold"])
    np.testing.assert_allclose(
        a["totals"][:, 0], 1 - z["ap_p"][:, 0], atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(
        a["totals"][:, 0], expected["loss"][:, 0], atol=1e-10, rtol=0
    )
    pairs = expected["pair"][:, 0].sum(1)
    np.testing.assert_allclose(
        a["totals"][:, 1], pairs[:, 1] / pairs[:, 0], atol=1e-12, rtol=0
    )
    src = a["source_id"]
    sizes = np.bincount(src)[src]
    idx = 25 * a["fold"][src] + a["class_id"]
    aggregate = np.zeros((50, 2))
    np.add.at(aggregate, idx, a["totals"] / sizes[:, None] / 50)
    sums = a["sums"].astype(float)
    same = a["photo_class"][None, :] == np.arange(25)[:, None]
    for mask in (same, ~same):
        values = (sums * mask[None, :, :, None]).sum(2).reshape(50, 2)
        np.testing.assert_allclose(values, aggregate, atol=1e-7, rtol=0)
    return a, q


def analyze(a, quality, universe, column):
    gl = a["photo_class"]
    valid = np.ones(len(gl), dtype=bool) if universe == "all" else a["fold"] == 2
    assert valid.sum() == (17100 if universe == "all" else 14600)
    stats = {}
    for f in (0, 1):
        for label in range(25):
            sl = valid & (gl == label)
            own = (np.arange(25) == label)[:, None]
            other = ~own
            train = a["sums"][f, :, :, column][:, sl].astype(float)
            test = a["sums"][1 - f, :, :, column][:, sl].astype(float)
            traffic = (train * other).sum(0, keepdims=True)
            outside = (traffic - train * other) / 23
            high = top10(train)
            low_norm = top10(-quality[sl, 0])
            low_agreement = top10(-quality[sl, 1])
            for key, w, side in (
                ("difficult_positive", high, own),
                ("pair_negative", high, other),
                ("generic_negative", top10(outside), other),
                ("low_norm_positive", low_norm, own),
                ("low_norm_negative", low_norm, other),
                ("low_agreement_positive", low_agreement, own),
                ("low_agreement_negative", low_agreement, other),
            ):
                record = stats.setdefault(key, np.zeros((25, 2)))
                record[:, 0] += (test * w * side).sum(1) / 2
                record[:, 1] += (test * side).sum(1) / 2
    return stats


def report():
    a, q = check()
    draws = np.vstack(
        [
            np.ones(25),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
        ]
    )
    output = []
    for universe in ("all", "non_source"):
        for j, measure in enumerate(("loss", "inversions")):
            stats = analyze(a, q, universe, j)
            shares = {}
            for key, rows in stats.items():
                v = draws @ rows
                assert v[:, 1].min() > 0
                shares[key] = 100 * v[:, 0] / v[:, 1]
            shares["specific_minus_generic"] = (
                shares["pair_negative"] - shares["generic_negative"]
            )
            shares["specific_minus_difficult"] = (
                shares["pair_negative"] - shares["difficult_positive"]
            )
            for key, v in shares.items():
                lo, hi = np.quantile(v[1:5001], [0.025, 0.975])
                lb, ub = np.quantile(v[1:], [0.025 / 4, 1 - 0.025 / 4])
                output.append([universe, measure, key, v[0], lo, hi, lb, ub])
                if measure == "loss":
                    print(universe, key, np.round([v[0], lo, hi, lb, ub], 3))
    save(
        "burden",
        "scope metric group share_percent low high low_bonf4 high_bonf4",
        output,
    )


if __name__ == "__main__":
    report()
