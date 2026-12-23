"""Analytic AP limits and out-of-source Spearman tests for the two sketch statistics."""

import numpy as np

from experiments.ext1_visual_error_audit.details import ci, cluster, load
from experiments.ext1_visual_error_audit.gap_report import save
from experiments.ext1_visual_error_audit.transfer_report import BASE, verify_order


def rho(x, y, count):
    """Recompute midranks (up to a constant) under each bootstrap multiplicity."""

    def mid(z):
        kernel = (z[:, None] < z[None, :]).astype(float) + 0.5 * (
            z[:, None] == z[None, :]
        )
        return count @ kernel - 0.5 * count.sum(1, keepdims=True)

    a, b = mid(x), mid(y)
    return (count * a * b).sum(1) / np.sqrt(
        (count * a * a).sum(1) * (count * b * b).sum(1)
    )


def report():
    z, m = load("zero")
    u, um = load("support-bound")
    a, _ = load("bilinear-transfer")
    s, _ = load("support-sketch")
    div, _ = load("disjoint-patch")
    verify_order(z, a)
    for v in (u, s, div):
        for k in ("source_id", "class_id", "photo_class"):
            np.testing.assert_array_equal(z[k], v[k])
    assert um["seed"] == 42 and um["base_commit"] == BASE and um["seen"] == 0
    assert (
        um["branch"] == "research/sketch-bilinear-evidence" and um["gpu"] == "Tesla T4"
    )
    assert (
        um["coverage"] == m["coverage"]
        and um["inputs"] == m["tensors"]
        and um["checkpoint"] == m["checkpoint"]
    )
    assert um["widths"] == [1e-4, 1e-3]
    cls = z["class_id"]
    src = z["source_id"]
    fixed = z["ap_p"][:, 0].astype(float) * 100
    trial = a["sketch"][:, 0].astype(float) * 100
    delta = trial - fixed
    bound = u["bound"] * 100
    assert bound.shape == (len(cls), 2) and bound.max() <= 100
    assert (bound[:, 1] >= bound[:, 0]).all() and np.min(bound[:, 0] - fixed) > -1e-4
    summary = []
    for j, w in enumerate(um["widths"]):
        gap = bound[:, j] - fixed
        excess = trial - bound[:, j]
        result = [
            w,
            bound[:, j].mean(),
            gap.mean(),
            *ci(cluster(gap[:, None], cls))[0],
            excess.mean(),
            *ci(cluster(excess[:, None], cls))[0],
        ]
        summary.append(result)
        print("limit", np.round(result, 6))
    save(
        "support-bound",
        "width max_map gain low high trial_excess low_excess high_excess",
        summary,
    )
    win = 100 * (1 - s["table"][:, 0, [6, 11]].astype(float))
    assert win.shape == (len(cls), 2)
    fold = div["fold"][src]
    h = 25 * fold + cls
    weights = 1 / np.bincount(src)[src]
    np.testing.assert_allclose(np.bincount(h, weights), 50, atol=1e-8)
    features = np.column_stack([win, delta])
    halves = np.zeros((50, 3))
    np.add.at(halves, h, features * weights[:, None] / 50)
    halves = halves.reshape(2, 25, 3)
    counts = np.vstack(
        [
            np.ones(25, dtype=int),
            np.random.default_rng(42).multinomial(25, np.full(25, 1 / 25), size=50000),
        ]
    )
    tests = []
    for k, name in enumerate(["concentration", "opposition"]):
        r = []
        for j in (0, 1):
            x, y = halves[j, :, k], halves[1 - j, :, 2]
            vals = rho(x, y, counts)
            assert np.isfinite(vals).all()
            for count, calc in zip(counts[:4], vals[:4], strict=True):

                def brute(z, count=count):
                    draw = np.repeat(z, count)
                    return np.array(
                        [(draw < v).sum() + 0.5 * (draw == v).sum() for v in draw]
                    )

                np.testing.assert_allclose(
                    np.corrcoef(brute(x), brute(y))[0, 1], calc, atol=1e-10
                )
            r.append(vals)
        mean = (r[0] + r[1]) / 2
        lo, hi = np.quantile(mean[1:], [0.025 / 2, 1 - 0.025 / 2])
        row = [
            name,
            r[0][0],
            r[1][0],
            mean[0],
            lo,
            hi,
            int(lo > 0 and r[0][0] > 0 and r[1][0] > 0),
        ]
        print(name, np.round(row[1:], 4))
        tests.append(row)
    save(
        "support-link",
        "measure first_second second_first mean low_bonf2 high_bonf2 positive",
        tests,
    )
    rows = []
    for i, label in enumerate(m["classes"]):
        k = cls == i
        rows.append(
            [
                label,
                k.sum(),
                fixed[k].mean(),
                trial[k].mean(),
                delta[k].mean(),
                *win[k].mean(0),
                bound[k, 1].mean(),
                *halves[:, i, :].flatten(),
            ]
        )
    save(
        "support-class-gain",
        "label queries fixed trial delta concentrated opposition bound concentration_A opposition_A delta_A concentration_B opposition_B delta_B",
        rows,
    )
    print(
        "gains",
        sum(r[4] > 0 for r in rows),
        "range",
        [(r[0], round(r[4], 4)) for r in sorted(rows, key=lambda x: x[4])[::24]],
    )
    return [v[-1] for v in tests]


if __name__ == "__main__":
    report()
