"""Validate the propagated paths against context and shared-message controls."""

import numpy as np

from experiments.photo_context_origin.verify import ROOT, DIR, LABELS, SPLITS, effect, read, sha, readout

CONDITIONS = ("both", "parallel", "full_mean", "full_fixed", "indirect", "neither",
              "only_mean", "only_fixed", "broadcast", "constant")


def check(split):
    p = DIR/f"stack-{split}.json"
    old = DIR/f"broadcast-{split}.json"
    m, ref = read(p), read(old)
    assert m["commit"] == "4136e8c3692c9b36ef997bbf888d4d1626c283dc" and m["branch"] == "research/photo-context-origin"
    assert max(m["errors"]) < 1e-4 and len(m["results"]) == len(CONDITIONS)
    for k in ("split", "device", "queries", "photos", "columns", "classes", "coverage", "seed"):
        assert m[k] == ref[k]
    assert m["anchors"] == 4096 and len(m["errors"]) == 2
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
        np.testing.assert_allclose(fixed, b["fixed"], atol=1e-6)
        with np.load(DIR/f"context-{split}.npz") as baseline:
            for here, old_key in (("both", "block8"), ("neither", "only_mlp")):
                now, before = a[here+"_ranks"], baseline[old_key+"_ranks"]
                print(split, here, "replication", abs(now-before).mean(0), abs(now-before).max(0))
                assert np.abs(now-before).mean(0).max() < .1
                np.testing.assert_array_equal(now < 11, before < 11)
        q = a["class_id"]
        n = np.bincount(labels["gallery_class"])[q]
        track = {}
        for key, record in m["results"].items():
            track[key] = readout(a, key, n, record, m["photos"])
            print(split, key, record["source"], record["within"], round(track[key][:, 0].mean()*100, 4))
        changes = {}
        for first, second in (("full_mean", "full_fixed"), ("only_mean", "only_fixed"),
                              ("broadcast", "constant"), ("both", "full_mean"), ("both", "parallel"),
                              ("parallel", "neither"), ("indirect", "neither"), ("both", "neither")):
            changes[first+"-"+second] = track[first]-track[second]
        changes["interaction"] = track["both"]-track["parallel"]-track["indirect"]+track["neither"]
        for key, delta in changes.items():
            print(split, key, "win", effect(delta[:, 0], q), "top ten", effect(delta[:, 1], q),
                  "margin", effect(delta[:, 3], q, scale=1))
        return fixed


if __name__ == "__main__":
    first, second = [check(s) for s in SPLITS[:2]]
    np.testing.assert_allclose(first, second, atol=1e-6)
