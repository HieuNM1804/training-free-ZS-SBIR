"""Check AP tie envelopes against official evaluation and exhaustive small cases."""

import itertools

import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.gap_report import save


def exhaustive():
    groups = (2, 3, 2)
    ok = 0
    for hits in itertools.product(*(range(n + 1) for n in groups)):
        total = sum(hits)
        if total == 0:
            continue
        tally = offset = 0
        lo = hi = 0.0
        options = []
        for n, c in zip(groups, hits, strict=True):
            options.append(
                list(itertools.combinations(range(offset + 1, offset + n + 1), c))
            )
            for j in range(1, c + 1):
                lo += (tally + j) / (offset + n - c + j) / total
                hi += (tally + j) / (offset + j) / total
            offset += n
            tally += c
        scores = []
        for state in itertools.product(*options):
            positives = list(itertools.chain(*state))
            scores.append(
                sum((i + 1) / rank for i, rank in enumerate(positives)) / total
            )
        np.testing.assert_allclose(
            [lo, hi], [min(scores), max(scores)], atol=1e-12, rtol=0
        )
        ok += 1
    print("checked", ok, "exact tie structures")


def report():
    exhaustive()
    rows = []
    for key, source in (("fixed", "writer-base"), ("writer", "writer-transfer")):
        a, m = load("ties-" + key)
        v, vm = load(source)
        for field in (
            "inputs",
            "branch",
            "base_commit",
            "coverage",
            "checkpoint",
            "seed",
            "seen",
        ):
            assert m[field] == vm[field]
        for field in ("source_id", "class_id", "photo_class"):
            np.testing.assert_array_equal(a[field], v[field])
        d = a["value"]
        assert d.shape == (14179, 12)
        np.testing.assert_array_equal(d[:, 7:11], v[key][:, [0, 1, 3, 4]])
        assert (
            (d[:, 0] <= d[:, 1]).all()
            and d[:, 0].min() >= 0
            and d[:, 1].max() <= 1.0000001
        )
        assert (d[:, 0] - d[:, 7]).max() < 2e-5 and (d[:, 7] - d[:, 1]).max() < 2e-5
        np.testing.assert_array_equal(d[:, 2] > 0, d[:, 3] > 0)
        np.testing.assert_allclose(
            d[d[:, 3] == 0, 0], d[d[:, 3] == 0, 1], atol=1e-13, rtol=0
        )
        assert d[:, 4].max() <= 17100 and (d[:, 5] >= d[:, 6]).all()
        assert m["columns"][-1] == "official_tie" and (d[:, 11] >= d[:, 9]).all()
        entry = [
            key,
            *list(100 * d[:, [0, 7, 1]].mean(0)),
            int((d[:, 9] > 1).sum()),
            int(d[:, 9].max()),
            int((d[:, 3] > 0).sum()),
            int((d[:, 5] > 1).sum()),
            int(d[:, 5].max()),
            float(d[:, 4].mean()),
            int((d[:, 11] > 1).sum()),
            int(d[:, 11].max()),
        ]
        print(key, np.round(entry[1:], 6))
        rows.append(entry)
    print("best upper bound vs fixed lower", rows[1][3] - rows[0][1])
    save(
        "ties",
        "method min_mAP mAP max_mAP n_source_tie max_source_tie n_mixed n_top_tie max_top_tie average_unique n_score_source_tie max_score_source_tie",
        rows,
    )


if __name__ == "__main__":
    report()
