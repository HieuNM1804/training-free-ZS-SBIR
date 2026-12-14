"""Check the two controls against the preceding relay experiment before summing contrasts."""

import numpy as np

from experiments.photo_context_origin.verify import ROOT, DIR, LABELS, SPLITS, effect, read, sha, readout

CONDITIONS = ("parallel", "mean", "fixed", "numerator", "denominator", "uniform")


def check(split):
    p = DIR/f"broadcast-{split}.json"
    old = DIR/f"relay-{split}.json"
    m, ref = read(p), read(old)
    assert m["commit"] == "31ee6258d36f961973ad2eac51d6f82e38c8726a" and m["branch"] == "research/photo-context-origin"
    assert max(m["errors"]) < 1e-4 and len(m["results"]) == 8*len(CONDITIONS)
    for k in ("split", "device", "queries", "photos", "columns", "classes", "coverage", "seed"):
        assert m[k] == ref[k]
    assert m["anchors"] == 4096 and len(m["errors"]) == 3 and max(m["errors"][:2]) < 1e-6
    assert m["bank_sha256"] == read(ROOT/f"docs/results/static-patch-read/results/full-{split}.json")["bank"]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    assert sha(p.with_suffix(".npz")) == m["npz_sha256"]
    assert sha(old.with_suffix(".npz")) == ref["npz_sha256"]
    with np.load(p.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as b, np.load(
            LABELS/f"specificity-{split}.npz") as labels:
        for k in ("class_id", "query_index", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        fixed = a["fixed"]
        assert fixed.shape == (8, 768) and np.isfinite(fixed).all()
        q = a["class_id"]
        n = np.bincount(labels["gallery_class"])[q]
        track = {}
        for key, record in m["results"].items():
            track[key] = readout(a, key, n, record, m["photos"])
        changes = {}
        for i in range(1, 9):
            base, mean, common, num, den, uniform = [track[k+str(i)] for k in CONDITIONS]
            for k in ("parallel", "mean"):
                before, now = b[f"{k}{i}_ranks"], a[f"{k}{i}_ranks"]
                assert np.abs(before-now).mean(0).max() < .02
                np.testing.assert_array_equal(before < 11, now < 11)
            numerator = ((num-base)+(mean-den))/2
            denominator = ((den-base)+(mean-num))/2
            np.testing.assert_allclose(numerator+denominator, mean-base, atol=1e-10)
            effects = dict(total=mean-base, image=mean-common, fixed=common-base, numerator=numerator,
                           denominator=denominator, nonlinear=uniform-base, varying=num-uniform)
            print(split, "layer", i, "hits", [int(track[k+str(i)][:, 1].sum()) for k in CONDITIONS],
                  "win", np.round([100*d[:, 0].mean() for d in effects.values()], 4))
            for key, value in effects.items():
                changes[key] = changes.get(key, 0)+value
        for name, v in changes.items():
            print(split, name, "win", effect(v[:, 0], q), "source", effect(v[:, 1], q),
                  "sum of separate changes", v[:, 1].sum())
        return fixed


if __name__ == "__main__":
    first, second = [check(s) for s in SPLITS[:2]]
    np.testing.assert_allclose(first, second, atol=1e-6)
