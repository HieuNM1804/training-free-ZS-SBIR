"""Disentangle drawing and attention support after scoring, on Sketchy Ext-1 only.

Reads the zero-data audit, never computes a retrieval embedding. The sketch pairs
come from actual repeated drawings. Only the analysis sees source and class IDs.
"""

import csv
from pathlib import Path
import sys
import numpy as np

from experiments.ext1_visual_error_audit.details import ci, cluster, load, sha


def read_pairs():
    a, meta = load("zero")
    x, m = load("support")
    assert meta["seen"] == 0 and meta["tensors"] == m["inputs"]
    assert m["code"] == sha(Path(__file__).with_name("support.py"))
    s, c = a["source_id"], a["class_id"]
    _, group, n = np.unique(s, return_inverse=True, return_counts=True)
    order = np.argsort(group, kind="stable")
    starts = np.r_[0, n.cumsum()[:-1]]
    i, j = np.concatenate([order[lo + np.array(np.triu_indices(k, 1)).T]
                           for lo, k in zip(starts, n) if k > 1]).T
    assert len(i) == sum(n * (n - 1) // 2) == 35852
    assert (s[i] == s[j]).all() and (c[i] == c[j]).all()

    def feature(name):
        return x["sketch"][:, m["features"].index(name)]

    edge, attention = map(feature, ("edge_effective_support", "attention_effective_support"))
    flat, blank = map(feature, ("flat_fraction", "flat_attention"))
    gap = attention - edge
    np.testing.assert_allclose(gap, feature("attention_minus_edge_support"))
    # Orient each pair by the larger attention support, never by its AP.
    flip = attention[i] < attention[j]
    i, j = np.where(flip, j, i), np.where(flip, i, j)
    de, dm = edge[i] - edge[j], attention[i] - attention[j]
    assert (dm > 0).all() and (de != 0).all() and (dm != de).all()
    ap = a["ap_p"][:, 0].astype(float) * 100
    effects = np.column_stack((ap[i] - ap[j], dm, de, (blank[i] - blank[j]) * 100))
    return group[i], c[order[starts]], effects, flat[i] == flat[j], (gap[i] > 0) & (gap[j] > 0)


def summarize():
    group, classes, effects, same, active = read_pairs()
    _, dm, de, db = effects.T
    all_pairs = np.ones(len(group), dtype=bool)
    cuts = [("all", all_pairs), ("equal_flat_count", same), ("both_positive_gap", active)]
    directions = (
        ("larger_gap", all_pairs, np.sign(dm - de)),
        ("larger_attention", all_pairs, 1),
        ("lower_edge", all_pairs, -np.sign(de)),
        ("similar_edge", np.abs(de) <= 1, 1),
        ("similar_attention", dm <= 1, -np.sign(de)),
        ("edge_decreases", de < 0, 1),
        ("attention_grows_more", (de > 0) & (de < dm), 1),
        ("edge_grows_more", de > dm, 1),
        ("less_flat_attention", db < 0, 1),
        ("gap_and_blank_agree", (dm - de) * db > 0, np.sign(dm - de)),
        ("gap_and_blank_disagree", (dm - de) * db < 0, np.sign(dm - de)),
    )
    rows = []
    for cohort, mask in cuts:
        assert sum((mask & t[1]).sum() for t in directions[5:8]) == mask.sum()
        for label, sub, sign in directions:
            take = mask & sub
            ids, inv, counts = np.unique(group[take], return_inverse=True, return_counts=True)
            labels = classes[ids]
            assert len(np.unique(labels)) == 25
            obs = (effects * np.broadcast_to(sign, len(group))[:, None])[take]
            # Give each source the same weight, even when it has more drawings.
            z = np.zeros((len(ids), 4))
            np.add.at(z, inv, obs)
            z /= counts[:, None]
            mean = z.mean(0)
            lo, hi = ci(cluster(z, labels))[0]
            by_class = np.bincount(labels, weights=z[:, 0]) / np.bincount(labels)
            omit = np.array([z[labels != j, 0].mean() for j in range(25)])
            rows.append((cohort, label, len(obs), len(ids), *mean, lo, hi,
                         int((by_class < 0).sum()), omit.min(), omit.max()))
    return rows


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("cohort", "contrast", "pairs", "sources", "delta_ap", "delta_Nm",
                     "delta_Ne", "delta_flat_attention_pp", "ci_low", "ci_high",
                     "negative_classes", "omit_min", "omit_max"))
    for row in summarize():
        writer.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in row])
