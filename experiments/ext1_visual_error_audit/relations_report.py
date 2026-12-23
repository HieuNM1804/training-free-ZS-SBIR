"""Do independently observed domain directions explain *which* classes steal AP?"""

import numpy as np

from experiments.ext1_visual_error_audit.details import ci, load
from experiments.ext1_visual_error_audit.gap_report import save


def offdiag(x):
    n = x.shape[0]
    return x[~np.eye(n, dtype=bool)].reshape(n, n - 1)


def correlations(gram):
    n = gram.shape[1]
    t = np.eye(n) - 1 / n
    g = np.einsum("ij,ajbk,kl->aibl", t, gram, t, optimize=True)
    length = np.sqrt(np.diag(g.reshape(5 * n, 5 * n))).reshape(5, n)
    assert length.min() > 1e-7
    return g / length[:, :, None, None] / length[None, None, :, :]


def geometry(g):
    a, b = [offdiag(g[k, :, k] - g[k + 2, :, k + 2]) for k in (0, 1)]
    return (a * b).mean(), np.sqrt(((a * a + b * b) / 2).mean())


def unit(x):
    length = np.linalg.norm(x, axis=1, keepdims=True)
    assert length.min() > 1e-9
    return x / length


def rank(x):
    # Average ranks with ties for each 24-class row.
    d = x[:, :, None] - x[:, None, :]
    v = (d > 0).sum(2) + 0.5 * (d == 0).sum(2)
    return unit(v - v.mean(1, keepdims=True))


def residual(x, base):
    return unit(x - (x * base).sum(1, keepdims=True) * base)


def paired(x, y):
    return (x * y).sum(1)


def evidence(g, half, loss):
    p = offdiag(g[half + 2, :, 4])
    q = offdiag(g[half, :, 4])
    sk = offdiag(g[half, :, half])
    gap, base, target = rank(q - p), rank(p), rank(offdiag(loss))
    partial = paired(residual(gap, base), residual(target, base))
    # Algebraic cross-check with the scalar partial correlation formula.
    x, y, z = paired(gap, target), paired(gap, base), paired(target, base)
    exact = (x - y * z) / np.sqrt((1 - y * y) * (1 - z * z))
    np.testing.assert_allclose(partial, exact, rtol=0, atol=1e-12)
    return np.column_stack(
        [z, paired(rank(sk), target), paired(rank(q), target), x, partial]
    )


def report():
    a, m = load("disjoint-patch")
    z, _ = load("zero")
    assert m["stages"][-1] == "mlp11" and m["seen"] == 0
    for k in ("class_id", "source_id", "photo_class"):
        np.testing.assert_array_equal(a[k], z[k])
    raw = a["gram"][-1]
    g = correlations(raw)
    product, rms = geometry(g)
    leave = []
    for k in range(25):
        rows = np.arange(25) != k
        leave.append(geometry(correlations(raw[:, rows][:, :, :, rows]))[0])
    print(
        "replicated squared difference",
        product,
        "naive RMS",
        rms,
        "leave-one-class",
        min(leave),
        max(leave),
    )
    save(
        "relations-geometry",
        "all rms leave_min leave_max",
        [[product, rms, min(leave), max(leave)]],
    )
    cost = z["loss"].sum(2)
    np.testing.assert_allclose(cost.sum(1), 1 - z["ap_p"][:, 0], atol=1e-6, rtol=0)
    ids, pos, counts = np.unique(
        z["source_id"], return_inverse=True, return_counts=True
    )
    source_loss = np.zeros((len(ids), 25))
    np.add.at(source_loss, pos, cost)
    source_loss /= counts[:, None]
    fold, cl = a["fold"][ids], z["photo_class"][ids]
    results, query_results, losses = [], [], []
    for k in (0, 1):
        other = fold != k
        assert set(fold[other]) == {1 - k} and (np.bincount(cl[other]) == 50).all()
        loss = np.zeros((25, 25))
        np.add.at(loss, cl[other], source_loss[other] / 50)
        np.testing.assert_allclose(loss.diagonal(), 0, atol=1e-9)
        losses.append(loss)
        results.append(evidence(g, k, loss))
        use = a["fold"][z["source_id"]] != k
        by_query = np.zeros((25, 25))
        labels = z["class_id"][use]
        np.add.at(by_query, labels, cost[use])
        by_query /= np.bincount(labels)[:, None]
        query_results.append(evidence(g, k, by_query))
    terms = ["photo", "sketch", "cross", "delta", "partial"]
    both = np.mean(results, axis=0)
    draws = np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=5000) / 25
    bounds = ci(draws @ both)
    rows = []
    for j, key in enumerate(terms):
        row = [
            key,
            results[0][:, j].mean(),
            results[1][:, j].mean(),
            both[:, j].mean(),
            *bounds[j],
            int((both[:, j] > 0).sum()),
        ]
        rows.append(row)
        print(key, np.round(row[1:], 4))
    save("relations", "contrast A_to_B B_to_A mean low high positive_classes", rows)
    query_mean = np.mean(query_results, axis=0)
    variants = []
    for unit, v in (("source", both), ("query", query_mean)):
        partial = v[:, -1]
        lo, hi = ci(draws @ partial[:, None])[0]
        keep = (partial.sum() - partial) / (len(partial) - 1)
        # Extra sensitivity to the three most influential rows in either direction.
        ordered = np.sort(partial)
        row = [
            unit,
            partial.mean(),
            lo,
            hi,
            np.median(partial),
            keep.min(),
            keep.max(),
            ordered[:-3].mean(),
            ordered[3:].mean(),
            int((partial > 0).sum()),
        ]
        print(unit, np.round(row[1:], 4))
        variants.append(row)
    save(
        "relations-sensitivity",
        "weight mean low high median leave_min leave_max drop_top3 drop_bottom3 positive",
        variants,
    )
    # Exploratory only: relate the geometry at each original stop to the fixed final loss.
    # Everything on the right side (query split, target cost, reference population) is held fixed.
    stages = []
    for model in ("patch", "cls"):
        table, info = load("disjoint-" + model)
        np.testing.assert_array_equal(table["fold"], a["fold"])
        for stage, values in zip(info["stages"], table["gram"], strict=True):
            if model == "cls" and stage == "input":
                continue
            geo = correlations(values)
            measured = np.mean([evidence(geo, j, losses[j]) for j in (0, 1)], axis=0)
            interval = ci(draws @ measured[:, 4:5])[0]
            diff = measured[:, 4] - both[:, 4]
            db = ci(draws @ diff[:, None])[0]
            stages.append(
                [model, stage, *measured.mean(0), *interval, diff.mean(), *db]
            )
    save(
        "relations-stages",
        "kind stage photo sketch cross delta partial low high gap_final gap_low gap_high",
        stages,
    )
    save(
        "relations-by-class",
        "class_index " + " ".join(terms),
        [[i, *v] for i, v in enumerate(both)],
    )


if __name__ == "__main__":
    report()
