"""Verify the pair counts, full-score replay, prompt partition and source-holdout tests."""

import numpy as np

from experiments.cls_ranking_mechanism.verify import COUNTS
from experiments.residual_word_evidence.verify import (
    DIR, OLD, SPLITS, provenance, replay, summary)

FIELDS = ("locked", "collision", "whole", "without", "residual", "chance",
          "excess", "text_plane", "outside")
METRICS = ("gap", "assign", "one", "both", "reverse", "shared", "tie")


def summary_ci(total, count, scale=100):
    rng = np.random.default_rng(42)
    i = rng.integers(len(count), size=(5000, len(count)))
    den = count[i].sum(1)
    assert den.min()>0
    draw = total[i].sum(1)/den
    return np.round(scale*np.array([total.sum()/count.sum(), *np.quantile(draw, [.025, .975])]), 6)


def inspect(record, title, den):
    totals = record[:, 0]
    counts = totals.sum()
    assert ((totals>=0) & (totals<=den) & (totals%2==0)).all()
    values = record[:, 1:].reshape(-1, len(FIELDS), len(METRICS))
    assert (values[:, :, 1:]>=0).all() and (values[:, :, 1:]<=totals[:, None, None]).all()
    assert (values[:, :, 1:]*2%1==0).all()
    np.testing.assert_allclose(values[:, :, 3:6].sum(-1), np.broadcast_to(totals[:, None], values.shape[:2]))
    np.testing.assert_allclose(values[:, :, 3]+.5*values[:, :, 5], values[:, :, 2])
    gap = values[:, :, 0]
    np.testing.assert_allclose(gap[:, 4], gap[:, 5]+gap[:, 6], atol=1e-8)
    np.testing.assert_allclose(gap[:, 6], gap[:, 7]+gap[:, 8], atol=1e-8)
    print(title, "pairs", int(counts), "of", int(den.sum()), "classes", int((totals>0).sum()))
    for name, row in zip(FIELDS, values.sum(0)/counts, strict=True):
        print(name, "gap assign one both reverse shared tie", np.round(row, 7))
    print("outside assignment", summary_ci(values[:, 8, 1], totals))
    for j in (4, 5, 7, 8):
        print(FIELDS[j], "gap", summary_ci(gap[:, j], totals, 1))
    # Uniform rank-two projector on the 599-dimensional centered vocabulary.
    expected = (2/599)*gap[:, 6]
    print("plane - isotropic gap", summary_ci(gap[:, 7]-expected, totals, 1))
    for primary, old in ((8, 2), (8, 4), (8, 6), (4, 2), (4, 3)):
        for met in (1, 2):
            change = values[:, primary, met]-values[:, old, met]
            print(FIELDS[primary], "-", FIELDS[old], METRICS[met],
                  summary_ci(change, totals), "classes up", int((change>0).sum()))
    return (values[:, 8, 1].sum()>counts/2 and
            (values[:, 8, 1:3].sum(0)>values[:, 2, 1:3].sum(0)).all())


def check(split):
    p, reference = DIR/f"exchange-full-{split}.json", OLD/f"full-{split}.json"
    m = provenance(p, reference, "exchange", "d241b870e8d90a2bd4fc113ee59e56ec0a466574")
    assert m["phase"]=="full" and m["panels"]==["full", "nonpilot_source"]
    assert m["strata"]==["four", "query"] and tuple(m["columns"])==FIELDS and tuple(m["metrics"])==METRICS
    with np.load(p.with_suffix(".npz")) as a, np.load(reference.with_suffix(".npz")) as old:
        replay(m, a, old)
        summary(a["original"], m["original"])
        q, source = a["class_id"], a["source_id"]
        outside = ~np.isin(source, source[old["pilot"]])
        np.testing.assert_array_equal(outside, a["other"])
        counts, x = a["counts"], a["exchange"]
        assert counts.shape==(len(m["classes"]), 2) and counts[:, 0].sum()==COUNTS[split][0]
        assert x.shape==(*counts.shape, 2, 1+len(FIELDS)*len(METRICS)) and np.isfinite(x).all()
        assert (x[:, 1, :, 0]<=x[:, 0, :, 0]).all()
        np.testing.assert_allclose(x.sum(0), m["totals"], atol=1e-9)
        np.testing.assert_array_equal(counts.sum(0), m["counts"])
        checks = []
        for j, active in enumerate((np.ones_like(outside), outside)):
            n = np.bincount(q[active])
            sizes = np.bincount(source[active])
            per_row = n[q[active]]-sizes[source[active]]
            np.testing.assert_array_equal(counts[:, j], np.bincount(q[active], weights=per_row))
            for k, key in enumerate(m["strata"]):
                title = " ".join((split, m["panels"][j], key))
                checks.append(inspect(x[:, j, k], title, counts[:, j]))
        return all(checks)


if __name__=="__main__":
    print("Follow up source mechanism", all([check(split) for split in SPLITS[:2]]))
