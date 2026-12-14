"""Audit event selection across all deletion outcomes using no extra inference."""

import numpy as np

from experiments.word_role_trajectory.verify import OLD, SPLITS, read, sha


def events(a, k, method="local"):
    pre = a[method+"_counts"][:, 0] < k
    outcome = np.unpackbits(a[method+"_bits"], axis=1, count=601).astype(bool)
    changed = outcome!=pre[:, None]
    idx, word = np.nonzero(changed)
    return idx, word, pre[idx], changed.sum(1)[idx]==1


def counts(keys, sign):
    _, keys = np.unique(np.column_stack(keys), axis=0, return_inverse=True)
    n = int(keys.max())+1
    p = np.bincount(keys[sign], minlength=n)
    m = np.bincount(keys[~sign], minlength=n)
    return p, m


def paired(keys, sign):
    p, m = counts(keys, sign)
    n = p+m
    return np.array([(n*(n-1)//2).sum(), (p*m).sum()])


def describe(keys, sign, src):
    p, m = counts(keys, sign)
    n = p+m
    pairs = paired(keys, sign)-paired([*keys, src], sign)
    assert pairs[0] >= pairs[1] >= 0
    return (len(n), int((n>1).sum()), int((p*m>0).sum()),
            int(np.minimum(p,m).sum()), int(pairs[0]), int(pairs[1]), round(100*pairs[1]/pairs[0], 5))


def check(split):
    f = OLD/f"deletions-{split}.npz"
    m = read(f.with_suffix(".json"))
    assert sha(f) == m["npz_sha256"]
    with np.load(f) as a:
        for method in ("plain", "local"):
            i, w, sign, one = events(a, m["k"], method)
            for label, keep in (("all", np.ones(len(i), dtype=bool)), ("single", one)):
                idx, word, positive = i[keep], w[keep], sign[keep]
                c, src = a["class_id"][idx], a["source_id"][idx]
                tag = split, method, label
                print(*tag, "events, distinct queries, needed, harmful", len(idx), len(np.unique(idx)),
                      int(positive.sum()), int((~positive).sum()))
                cells = describe([word, c], positive, src)
                pooled = describe([word], positive, src)
                print(*tag, "word", pooled)
                print(*tag, "class", describe([c], positive, src))
                print(*tag, "word-class", cells)
                across = np.array(pooled[4:6])-np.array(cells[4:6])
                print(*tag, "same word different classes", across, round(100*across[1]/across[0], 5))
                assert tuple(paired([word, c], positive)) == tuple(
                    paired([word, c, src], positive)+np.asarray(cells[4:6]))


if __name__ == "__main__":
    for name in SPLITS[:2]:
        check(name)
