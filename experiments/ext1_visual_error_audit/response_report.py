"""Class-clustered paired diagnosis of a frozen readout's response to one photo."""

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import (
    BASE,
    interval,
    verify_order,
)
from experiments.ext1_visual_error_audit.gap_report import save


def collect():
    z, m = load("zero")
    raw, _ = load("burden-cost")
    q, _ = load("burden-quality")
    data = []
    for form in ("linear", "gram"):
        a, log = load("response-" + form)
        verify_order(z, a)
        assert (
            log["branch"] == "research/frozen-photo-response"
            and log["base_commit"] == BASE
            and log["role"] == form
        )
        assert (
            log["seen"] == 0
            and log["seed"] == 42
            and log["coverage"] == m["coverage"]
            and log["gpu"] == "Tesla T4"
        )
        assert log["columns"] == ["full", "diagonal", "length", "edge"]
        assert (
            log["inputs"] == m["tensors"]
            and log["checkpoint"] == m["checkpoint"]
            and log["cache"]["input"] == m["tensors"]["photo"]
        )
        x = a["stats"]
        assert (
            x.shape == (17100, 4)
            and x[:, :3].min() > 0
            and x[:, 3].min() >= 0
            and np.isfinite(x).all()
        )
        np.testing.assert_allclose(x[:, 2], q["quality"][:, 0], atol=1e-9, rtol=1e-9)
        data.append(x)
    np.testing.assert_allclose(*data, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(raw["photo_class"], z["photo_class"])
    print("max formulation difference", abs(data[0] - data[1]).max())
    return z["photo_class"], data[0], raw["sums"][:, :, :, 0].astype(float).mean(0)


def mid(x):
    v = np.sort(x)
    return (v.searchsorted(x, side="left") + v.searchsorted(x, side="right")) / (
        2 * len(x)
    )


def analyze(labels, x, y, bins):
    rng = np.random.default_rng(42)
    result = []
    coverage = []
    for cls in range(25):
        idx = labels == cls
        a = x[idx]
        costs = y[:, idx]
        other = rng.permutation(np.flatnonzero(np.arange(25) != cls))
        first = costs[other[:12]].mean(0)
        second = costs[other[12:]].mean(0)
        pos = costs[cls]
        neg = costs[other].mean(0)
        np.testing.assert_allclose((first + second) / 2, neg, atol=1e-13)
        target = np.column_stack([neg, pos, first, second])
        old = np.column_stack([mid(a[:, 2]), mid(a[:, 3])])
        group = np.floor(bins * old).astype(int)
        members = group[:, 0] * bins + group[:, 1]
        i, j = np.triu_indices(len(a), 1)
        ok = members[i] == members[j]
        i, j = i[ok], j[ok]
        assert len(i) > 0
        diff = abs(old[i] - old[j])
        assert np.max(diff) <= 1 / bins + 1e-12
        coverage.append(
            [cls, len(a), len(np.unique(np.r_[i, j])), len(i), *diff.mean(0)]
        )
        sign = np.sign(a[i, :2] - a[j, :2])
        outcome = np.sign(target[i] - target[j])
        concordance = sign.T @ outcome / len(i)
        result.append(
            np.column_stack(
                [concordance[:, :2], concordance[:, :2].sum(1), concordance[:, 2:]]
            )
        )
    return np.array(result), np.array(coverage)


def report():
    labels, x, y = collect()
    rows = []
    decision = []
    by_class = []
    coverage = []
    w = (
        np.vstack(
            [
                np.ones(25, dtype=int),
                np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
            ]
        )
        / 25
    )
    for bins in (10, 5, 1):
        results, match = analyze(labels, x, y, bins)
        assert results.shape == (25, 2, 5)
        coverage.extend([[bins, *v] for v in match])
        print(
            "pairs",
            bins,
            match[:, 1:4].sum(0),
            np.average(match[:, 4:], axis=0, weights=match[:, 3]),
        )
        for j, key in enumerate(("full", "diagonal")):
            estimates = w @ results[:, j]
            ci = interval(estimates, 6)
            status = (
                estimates[0, 0] >= 0.1
                and ci[0, 0] > 0
                and ci[2, 0] > 0
                and estimates[0, 3:].min() > 0
            )
            if bins == 10:
                decision.append(bool(status))
                by_class.extend([[k, key, *r] for k, r in enumerate(results[:, j])])
            for h, measure in enumerate(
                ("negative", "positive", "sum", "other_A", "other_B")
            ):
                rows.append(
                    [
                        bins,
                        key,
                        measure,
                        estimates[0, h],
                        *ci[h],
                        int((results[:, j, h] > 0).sum()),
                    ]
                )
            print(key, estimates[0].round(6))
            if bins == 10:
                print("bounds", ci[:3].round(6))
    save(
        "response",
        "bins statistic quantity mean low_bonf6 high_bonf6 classes_positive",
        rows,
    )
    save(
        "response-classes",
        "class_index statistic negative positive sum other_A other_B",
        by_class,
    )
    save(
        "response-coverage",
        "bins class_index total used pairs mean_length_rank_gap mean_edge_rank_gap",
        coverage,
    )
    print("qualify", decision)
    return decision


if __name__ == "__main__":
    report()
