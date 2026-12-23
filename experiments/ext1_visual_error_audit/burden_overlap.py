"""Test whether the same gallery rows cause both kinds of loss on disjoint source sets."""

import csv

import numpy as np

from experiments.ext1_visual_error_audit.burden_report import check, top10
from experiments.ext1_visual_error_audit.details import DIR
from experiments.ext1_visual_error_audit.gap_report import save


def equal_groups(x):
    ranks = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    n = len(x)
    w = []
    for j in range(10):
        part = np.maximum(
            0, np.minimum(ranks + 1, n * (j + 1) / 10) - np.maximum(ranks, n * j / 10)
        )
        vals, idx, count = np.unique(x, return_inverse=True, return_counts=True)
        part = (np.bincount(idx, weights=part, minlength=len(vals)) / count)[idx]
        w.append(part)
    w = np.array(w)
    np.testing.assert_allclose(w.sum(0), 1, atol=1e-10)
    np.testing.assert_allclose(w.sum(1), n / 10, atol=1e-10)
    np.testing.assert_allclose(w[0], top10(-x), atol=1e-10)
    return w


def calculate(a, q, method):
    gl = a["photo_class"]
    stats = {}
    for fold in range(2):
        for k in range(25):
            use = gl == k
            src = a["sums"][fold][:, use, method].astype(float)
            target = a["sums"][1 - fold][:, use, :].astype(float)
            p = np.arange(25)[:, None] == k
            n = ~p
            average = (src * n).sum(0) / 24
            external = (average * 24 - src * n) / 23
            w = top10(src)

            def record(name, mask, weights, store=stats, test=target):
                table = store.setdefault(name, np.zeros((25, 2, 2)))
                table[:, :, 0] += (test * (weights * mask)[:, :, None]).sum(1) / 2
                table[:, :, 1] += (test * mask[:, :, None]).sum(1) / 2

            record("difficult_positive", p, w)
            record("pair_negative", n, w)
            record("generic_negative", n, top10(external))
            record("difficult_to_negative", n, w[k])
            record("generic_to_positive", p, top10(average))
            if method == 0:
                for i, name in enumerate(("norm", "agreement")):
                    dec = equal_groups(q[use, i])
                    for j, weight in enumerate(dec):
                        record(name + "_" + str(j + 1) + "_positive", p, weight)
                        record(name + "_" + str(j + 1) + "_negative", n, weight)
    return stats


def report():
    a, q = check()
    with (DIR.parent / "burden.csv").open() as f:
        ref = {
            (v["metric"], v["group"]): float(v["share_percent"])
            for v in csv.DictReader(f)
            if v["scope"] == "all"
        }
    draws = np.vstack(
        (
            np.ones(25),
            np.random.default_rng(42).multinomial(25, np.ones(25) / 25, size=5000),
        )
    )
    output, deciles = [], []
    for j, criterion in enumerate(("loss", "inversions")):
        data = calculate(a, q, j)
        shares = {}
        for group, table in data.items():
            v = (draws @ table.reshape(25, 4)).reshape(-1, 2, 2)
            assert v[:, :, 1].min() > 0
            shares[group] = 100 * v[:, :, 0] / v[:, :, 1]
            if (criterion, group) in ref:
                np.testing.assert_allclose(
                    shares[group][0, j], ref[criterion, group], atol=1e-8
                )
        if j == 0:
            for factor in ("agreement", "norm"):
                for sign in ("positive", "negative"):
                    seq = np.stack(
                        [shares[f"{factor}_{i}_{sign}"] for i in range(1, 11)]
                    )
                    np.testing.assert_allclose(seq.sum(0), 100, atol=1e-6)
                    np.testing.assert_allclose(
                        seq[0, 0, 0], ref["loss", f"low_{factor}_{sign}"], atol=1e-8
                    )
        for group, x in shares.items():
            prob = x[:, 1]
            assert np.min(prob) > 0
            rel = x[:, 0] / prob
            stats = np.column_stack([x, rel])
            summary = np.column_stack(
                [stats[0], np.quantile(stats[1:], [0.025, 0.975], axis=0).T]
            ).flatten()
            if group.startswith(("norm_", "agreement_")):
                fx, k, sign = group.split("_")
                deciles.append([fx, float(k), sign, *summary])
            else:
                print(criterion, group, summary.round(3))
                output.append([criterion, group, *summary])
    suffix = " ap_share low_ap high_ap pair_share low_pairs high_pairs relative_cost low_ratio high_ratio"
    save("burden-cross", "criterion group" + suffix, output)
    save("burden-deciles", "measure decile role" + suffix, deciles)


if __name__ == "__main__":
    report()
