"""Selection concentration and independent-source matching for the two locked banks."""

import numpy as np

from experiments.ext1_visual_error_audit.details import ci, cluster, load
from experiments.ext1_visual_error_audit.gap_report import save


def overlap(a):
    group = a["fold"]
    src = a["source_id"]
    pid = a["photo_ids"]
    qid = a["sketch_ids"]
    labels = a["photo_class"]
    freq = np.bincount(src, minlength=len(group))
    rows = []
    for side in (0, 1):
        i = np.where(group[src] == side)[0]
        j = np.where(group == side)[0]
        assert len(j) == 1250 and len(set(src[i])) == 1250
        q, p = np.zeros((2, 25, 3072))
        np.add.at(q, (labels[src[i]], qid[i]), 1 / freq[src[i]] / 50)
        np.add.at(p, (labels[j], pid[j]), 1 / 50)
        np.testing.assert_allclose(q.sum(1), 1, atol=1e-12)
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-12)
        rows.append((q, p))
    (qa, pa), (qb, pb) = rows
    qs = (qa * qb).sum(1)
    ps = (pa * pb).sum(1)
    cross = (qa * pb + qb * pa).sum(1) / 2
    return np.column_stack([qs, ps, cross, (qs + ps) / 2 - cross])


def report():
    base, bm = load("writer-base")
    bank, mm = load("writer-transfer")
    split, _ = load("disjoint-patch")
    summary, disjoint, matching, cases = [], [], [], []
    for name in ("writer", "rotated"):
        a, m = load("selection-" + name)
        for k in (
            "branch",
            "base_commit",
            "seed",
            "seen",
            "inputs",
            "coverage",
            "checkpoint",
        ):
            assert m[k] == bm[k] == mm[k]
        assert m["errors"] == [0, 0] and m["key"] == name and m["seen"] == 0
        for k in ("source_id", "class_id", "photo_class", "fold"):
            np.testing.assert_array_equal(a[k], split[k])
        x, y = base["fixed"].astype(float), bank[name].astype(float)
        for values, r in ((a["fixed_cos"], x), (a["new_cos"], y)):
            np.testing.assert_allclose(values[:, 0], r[:, 4], atol=2e-6, rtol=0)
        for role, n in (("sketch", 14179), ("photo", 17100)):
            stat = a[role + "_stats"]
            idx = a[role + "_ids"]
            assert (
                stat.shape == (n, 3)
                and idx.shape == (n,)
                and 0 <= idx.min()
                and idx.max() < 3072
            )
            assert (
                stat[:, 0].min() > 0 and stat[:, 0].max() <= 1 and stat[:, 2].min() >= 1
            )
            counts = np.bincount(idx, minlength=3072)
            prob = counts / n
            row = [
                name,
                role,
                np.count_nonzero(counts),
                100 * prob.max(),
                1 / (prob @ prob),
                stat[:, 1].mean(),
                stat[:, 0].mean(),
                100 * (stat[:, 0] >= 0.99).mean(),
                int((stat[:, 2] > 1).sum()),
            ]
            summary.append(row)
            print(name, role, "usage", np.round(row[2:], 4))
        ids = a["sketch_ids"]
        pool = a["photo_ids"]
        ref = a["match"]
        paired = ids == pool[a["source_id"]]
        np.testing.assert_array_equal(ref[:, 0], paired)
        gl = a["photo_class"]
        lab = a["class_id"]
        hist = np.zeros((25, 3072))
        np.add.at(hist, (gl, pool), 1)
        same = hist[lab, ids]
        np.testing.assert_allclose(
            ref[:, 1], (same - paired) / (np.bincount(gl)[lab] - 1), atol=1e-12
        )
        np.testing.assert_allclose(
            ref[:, 2],
            (hist.sum(0)[ids] - same) / (len(gl) - np.bincount(gl)[lab]),
            atol=1e-12,
        )
        for unit, values, fields, rows in (
            ("query", ref, ("source", "other_positive", "negative"), matching),
            (
                "class",
                overlap(a),
                ("sketch", "photo", "cross", "within_minus_cross"),
                disjoint,
            ),
        ):
            values = 100 * values
            bounds = ci(cluster(values, lab if unit == "query" else np.arange(25)))
            for k, term in enumerate(fields):
                rows.append([name, term, values[:, k].mean(), *bounds[k]])
            print(name, unit, values.mean(0).round(4), bounds[-1].round(4))
        new = a["new_cos"][:, 1] - a["new_cos"][:, 2]
        prev = a["fixed_cos"][:, 1] - a["fixed_cos"][:, 2]
        diffs = np.column_stack(
            [
                100 * x[:, 0],
                100 * y[:, 0],
                100 * (y[:, 0] - x[:, 0]),
                prev,
                new,
                new - prev,
            ]
        )
        sharp = a["sketch_stats"][:, 0] >= 0.99
        for key, mask in (
            ("all", np.ones(len(lab), dtype=bool)),
            ("paired", paired),
            ("different", ~paired),
            ("sharp", sharp),
            ("distributed", ~sharp),
        ):
            if not mask.any():
                print(name, key, "empty")
                continue
            count = int(mask.sum())
            selected = diffs[mask]
            v = np.column_stack((diffs * mask[:, None], mask))
            res = cluster(v, lab)
            active = res[:, -1] > 0
            bound = ci(res[active, :-1] / res[active, -1, None])
            cases.append(
                [
                    name,
                    key,
                    count,
                    len(np.unique(lab[mask])),
                    *selected.mean(0),
                    *bound[2],
                    *bound[5],
                    int(active.sum()),
                ]
            )
            if name == "writer" or key == "all":
                print(name, key, count, selected.mean(0).round(4))
    save(
        "selection",
        "bank side unique top_percent effective_ids mean_effective_soft mean_top_p sharp_percent argmax_ties",
        summary,
    )
    save("selection-halves", "bank comparison mean_pct low high", disjoint)
    save("selection-agreement", "bank comparison mean_pct low high", matching)
    save(
        "selection-subsets",
        "bank group n classes ap_before ap_after delta_ap margin_before margin_after delta_margin ap_low ap_high margin_low margin_high nonempty",
        cases,
    )


if __name__ == "__main__":
    report()
