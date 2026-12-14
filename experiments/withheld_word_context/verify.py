"""Independently verify pivotal events and use the original two-way interpolation."""

import numpy as np

from experiments.word_role_trajectory.verify import (ROOT, DIR as PRIOR, OLD, SPLITS, read, sha,
                                                      bracket, differences, effect)

DIR = ROOT/"docs/results/withheld-word-context/results"
NAMES = ("withheld", "inclusive", "permuted", "even", "odd", "frequency", "effective_size")


def check(s):
    f, g = DIR/f"context-{s}.json", PRIOR/f"trajectory-{s}.json"
    meta, ref = read(f), read(g)
    assert meta["names"] == list(NAMES) and meta["error"] < 1e-8
    assert meta["branch"] == "research/withheld-word-context" and meta["commit"] == "6d1eccf1f3faf8390912edf33cf71b19b1a89727"
    assert meta["anchors"] == 4096 and meta["deletions"] == ref["deletion_file"] == sha(OLD/f"deletions-{s}.npz")
    for item in (f, g):
        assert sha(item.with_suffix(".npz")) == read(item)["npz_sha256"]
    for k in ("device", "seed", "bank", "queries", "photos", "coverage", "classes", "split"):
        assert meta[k] == ref[k]
    for k, h in meta["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(f.with_suffix(".npz")) as a, np.load(g.with_suffix(".npz")) as b:
        for k in ("query_index", "source_id", "class_id", "word", "needed"):
            np.testing.assert_array_equal(a[k], b["local_"+k])
        x, old = a["diagnostics"], b["local_evidence"][:, 0]
        assert x.shape == (len(old), len(NAMES)) and np.isfinite(x).all() and meta["panel"] == len(old)
        error = abs(old-a["log_odds"])
        print(s, "odds error, mean, max", error.mean(), error.max())
        assert error.mean() < .001 and error.max() < .01
        w, needed = a["word"], a["needed"]
        size = 4096*np.exp(x[:, 6])
        assert 1-1e-5 < size.min() <= size.max() < 4096+1e-5
        print(s, "ESS quantiles across events", np.quantile(size, [.1, .25, .5, .75, .9]))
        print(s, "bank half abs discrepancy", abs(x[:, 3]-x[:, 4]).mean())
        rows = []
        for reverse in (False, True):
            ids = bracket(w, needed, old, reverse)
            i = ids[0]
            d = differences(x, ids, reverse)
            np.testing.assert_allclose(d[:, 5:], 0., atol=1e-10)
            v = w[i]
            print(s, "reverse", reverse, len(i), len(np.unique(v)))
            for name, values in zip((*NAMES[:5], "minus inclusive", "minus permuted"),
                                    (*d.T[:5], d[:, 0]-d[:, 1], d[:, 0]-d[:, 2]), strict=True):
                print(s, name, effect(values, v, 1), round(float((values>0).mean()), 5))
            rows.append(d[:, 0].mean() > max(0., d[:, 1].mean(), d[:, 2].mean()))
        return all(rows)


if __name__ == "__main__":
    flags = [check(s) for s in SPLITS[:2]]
    print("primary", all(flags))
