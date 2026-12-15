"""Evaluate the role of fixed head weights and the complementary AP numerator."""

import numpy as np

from experiments.name_concentration_origin.verify_full import (
    DIR, KEYS, SPLITS, effect, read, sha,
)


def credit(x):
    total, positive, head, hits = x.T
    assert (hits<=positive).all() and (hits<=200).all()
    # The original CPU topk(200) and topk(all) can handle exact ties differently.
    # The complement is defined as a difference of sums, not reordered by hand.
    h = head/hits.clip(min=1)
    fixed = head/np.minimum(positive, 200)
    return np.column_stack((total/positive, head/positive, (total-head)/positive,
                            h, fixed, h-fixed, hits))


def report(s):
    f = DIR/f"spread-full-{s}.npz"
    assert sha(f)==read(f.with_suffix(".json"))["npz_sha256"]
    with np.load(f) as a:
        q = a["class_id"]
        cells = [credit(a[key+"_sums"]) for key in KEYS]
        for tag, (b, c) in (("native", cells[:2]), ("locked", cells[2:])):
            d = c-b
            np.testing.assert_allclose(d[:, 0], d[:, 1]+d[:, 2], atol=1e-12)
            np.testing.assert_allclose(d[:, 3], d[:, 4]+d[:, 5], atol=1e-12)
            print(s, tag, "all, head/all, remainder, AP200, head/fixed, weight, count",
                  np.round(d.mean(0)*np.array([100]*6+[1]), 6))
            for j in range(7):
                print(s, tag, j, effect(d[:, j], q, 1 if j==6 else 100))
            both = (c[:, 6]>0)&(b[:, 6]>0)
            print(s, tag, "both nonempty", both.sum(), "head effect", effect(d[both, 3], q[both]),
                  "all effect", effect(d[both, 0], q[both]))
            print(s, tag, "lower full but higher prefix", np.sum((d[:, 0]<0)&(d[:, 3]>0)),
                  "opposite", np.sum((d[:, 0]>0)&(d[:, 3]<0)))


if __name__=="__main__":
    for split in SPLITS[:2]:
        report(split)
