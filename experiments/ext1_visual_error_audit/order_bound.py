"""No retrieval. Upper bound on query-independent ordering of irrelevant gallery rows."""

import numpy as np

from experiments.ext1_visual_error_audit import response_report as earlier
from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.direction_report import interval
from experiments.ext1_visual_error_audit.gap_report import save


def chunks(records, idx, grid):
    a, loc = np.unique(grid, return_inverse=True)
    pairs = []
    for v in range(len(a)):
        ids = idx[loc == v]
        if len(ids) > 1:
            i, j = np.triu_indices(len(ids), 1)
            pairs.append(np.stack([ids[i], ids[j]]))
    pairs = np.concatenate(pairs, 1)
    for i in range(0, pairs.shape[1], 8192):
        left, right = pairs[:, i : i + 8192]
        yield records[:, :, left] - records[:, :, right]


def analyze(receipts, labels, stats, bins):
    table = np.zeros((25, 2, 2, 7))
    for k in range(25):
        idx = np.flatnonzero(labels == k)
        group = np.floor(
            bins * np.column_stack([earlier.mid(stats[idx, j]) for j in (2, 3)])
        ).astype(int)
        grid = group[:, 0] * bins + group[:, 1]
        raw = receipts[:, np.arange(25) != k, :]
        for d in chunks(raw, idx, grid):
            assert d.shape[:2] == (2, 24)
            for f in (0, 1):
                train, test = d[1 - f], d[f]
                total = train.sum(0, keepdims=True)
                prediction = np.sign(total)
                out = np.sign(total - train)
                specific = np.sign(train)
                mixed = (test.min(0) < 0) & (test.max(0) > 0)
                for mode, y in enumerate((test, np.sign(test))):
                    den = abs(y).sum() if mode == 0 else y.size
                    bound = abs(y.sum(0)).sum()
                    single = (prediction * y).sum()
                    assert single <= bound + 1e-9
                    arr = [
                        den,
                        bound,
                        single,
                        (out * y).sum(),
                        (specific * y).sum(),
                        mixed.sum(),
                        mixed.size,
                    ]
                    table[k, f, mode] += arr
    assert np.min(table[:, :, :, 0]) > 0
    est = table[:, :, :, 1:5] / table[:, :, :, 0, None]
    assert est.min() >= -1.0000001 and est.max() <= 1.0000001
    assert (est[:, :, :, 0] + 1e-10 >= est[:, :, :, 1]).all()
    count = int(table[:, 0, 0, 6].sum())
    assert count == {10: 62261, 5: 246545, 1: 5925598}[bins]
    conflict = (table[:, :, 0, 5] / table[:, :, 0, 6]).mean(1)
    return est.mean(1), conflict, count


def report():
    a, _ = load("burden-cost")
    labels, stats, _ = earlier.collect()
    x = a["sums"][:, :, :, 0].astype(float)
    w = (
        np.vstack(
            [
                np.ones(25, dtype=int),
                np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=50000),
            ]
        )
        / 25
    )
    rows, comparisons, outcome = [], [], []
    for bins in (10, 5, 1):
        t, conflict, n = analyze(x, labels, stats, bins)
        print(bins, "pairs", n, "switch", round(conflict.mean(), 6))
        for j, key in enumerate(("weighted", "ordinal")):
            boot = w @ t[:, j]
            vals = boot[:, 3:] - boot[:, :3]
            bounds = interval(vals, 6)
            rows.append([bins, key, n, conflict.mean(), *boot[0]])
            print(key, boot[0].round(6))
            for i, k in enumerate(("upper", "fixed", "other")):
                comparisons.append([bins, key, k, vals[0, i], *bounds[i]])
            if bins == 10:
                print(bounds.round(6))
                outcome.append((bounds[:, 0] > 0).tolist())
    save(
        "order-bound",
        "bins weighting pairs switch_fraction upper fixed other same",
        rows,
    )
    save(
        "order-contrasts",
        "bins weighting against same_minus_reference low_bonf6 high_bonf6",
        comparisons,
    )
    print("positive", outcome)
    return outcome


if __name__ == "__main__":
    report()
