"""Exact AP-loss accounting, with unchanged fixed and writer rankings."""

import numpy as np

from experiments.ext1_visual_error_audit.details import ci, cluster, load
from experiments.ext1_visual_error_audit.gap_report import save


def report():
    a, m = load("loss-change")
    fixed, fm = load("writer-base")
    writer, wm = load("writer-transfer")
    sel, sm = load("selection-writer")
    for key in (
        "branch",
        "base_commit",
        "seed",
        "inputs",
        "coverage",
        "checkpoint",
        "seen",
    ):
        assert m[key] == fm[key] == wm[key] == sm[key]
    assert m["selection"] == sm["sha256"] and m["steps"] == ["fixed", "writer"]
    for k in ("source_id", "class_id", "photo_class"):
        np.testing.assert_array_equal(a[k], sel[k])
    loss = a["loss"]
    rev = a["pair"][:, :, :, 1]
    pairs = a["pair"][:, :, :, 0]
    pos = np.bincount(a["photo_class"])[a["class_id"]]
    count = pos * (17100 - pos)
    np.testing.assert_array_equal(pairs[:, 0], pairs[:, 1])
    np.testing.assert_array_equal(pairs[:, 0].sum(1), count)
    assert (rev >= 0).all() and (rev <= pairs).all()
    for j, v in enumerate((fixed["fixed"], writer["writer"])):
        np.testing.assert_allclose(
            loss[:, j], 1 - v[:, 0].astype(float), rtol=0, atol=1e-6
        )
    p = a["pair"][:, :, :, 2]
    r = a["recall"]
    np.testing.assert_allclose(p.sum(2), loss, rtol=0, atol=1e-11)
    np.testing.assert_allclose(r.sum(2), loss, rtol=0, atol=1e-11)
    np.testing.assert_allclose(
        a["terms"].sum((1, 2)), loss[:, 1] - loss[:, 0], rtol=0, atol=1e-11
    )
    labels = a["class_id"]
    rows = []

    def add(family, term, values):
        scaled = values * 100
        diff = scaled[:, 1] - scaled[:, 0]
        lo, hi = ci(cluster(diff[:, None], labels))[0]
        row = [family, term, *scaled.mean(0), diff.mean(), lo, hi]
        rows.append(row)
        print(family, term, np.round(row[2:], 4))

    add("ap_loss", "overall", loss)
    add("inversion_rate", "overall", rev.sum(2) / count[:, None])
    for j, name in enumerate(m["pairs"]):
        add("ap_loss", name, p[:, :, j])
        add("inversion_rate", name, rev[:, :, j] / count[:, None])
        add("recall_quarter", str(j + 1), r[:, :, j])
    add("ap_loss", "different_positive", p[:, :, :2].sum(2))
    add("ap_loss", "matching_negative", p[:, :, [1, 3]].sum(2))
    save("loss-change", "quantity group fixed writer change low high", rows)
    details = []
    for j, k in enumerate(("different_positive", "matching_positive", "all")):
        values = (a["terms"][:, j] if j < 2 else a["terms"].sum(1)) * 100
        stats = np.column_stack((values.mean(0), ci(cluster(values, labels))))
        for column, results in zip(
            ("wrong_before", "correct_before"), stats, strict=True
        ):
            details.append([k, column, *results])
        print(k, stats.round(4).tolist())
    save("loss-ranks", "positive_group rank_effect change low high", details)


if __name__ == "__main__":
    report()
