"""Attribute immediate differences only. Each block uses the unmodified preceding block."""

import numpy as np

from experiments.photo_context_origin.verify import ROOT, DIR, LABELS, SPLITS, effect, read, sha, readout

CONDITIONS = ("both", "parallel", "indirect", "neither", "local", "mean")


def check(split):
    p = DIR/f"relay-{split}.json"
    old = DIR/f"context-{split}.json"
    m, ref = read(p), read(old)
    assert m["commit"] == "fd8428a39f588ff4e83f1e800b116cb294ca8fd3" and m["branch"] == "research/photo-context-origin"
    assert max(m["errors"]) < 1e-4 and len(m["results"]) == 8*len(CONDITIONS)
    for k in ("split", "device", "queries", "photos", "columns", "classes", "coverage", "anchors", "seed"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    assert sha(p.with_suffix(".npz")) == m["npz_sha256"]
    assert sha(old.with_suffix(".npz")) == ref["npz_sha256"]
    with np.load(p.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as b, np.load(
            LABELS/f"specificity-{split}.npz") as labels:
        for k in ("class_id", "query_index", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        q = a["class_id"]
        n = np.bincount(labels["gallery_class"])[q]
        track = {}
        for key, record in m["results"].items():
            track[key] = readout(a, key, n, record, m["photos"])
        changes = {}
        for i in range(1, 9):
            y, parallel, indirect, neither, local, mean = [track[k+str(i)] for k in CONDITIONS]
            att = b[f"attention{i}_ranks"]
            old_state = np.column_stack((b[f"attention{i}_win"], att[:, 1] < 11, att[:, 0] < 11,
                                         b[f"attention{i}_margin"]))
            diff = abs(a[f"both{i}_ranks"]-b[f"block{i}_ranks"])
            assert diff.mean(0).max() < .02
            np.testing.assert_array_equal(a[f"both{i}_ranks"] < 11, b[f"block{i}_ranks"] < 11)
            edge = y-parallel
            response = ((indirect-neither)+edge)/2
            direct = ((parallel-neither)+(y-indirect))/2
            np.testing.assert_allclose(response+direct, y-neither, atol=1e-10)
            delta = dict(total_mlp=y-old_state, immediate=edge,
                         prior_input=parallel-old_state, local_gap=y-local, mean_gap=y-mean,
                         direct=direct, response=response)
            print(split, "layer", i, "hits", [int(track[k+str(i)][:, 1].sum()) for k in CONDITIONS],
                  "win changes", np.round([100*d[:, 0].mean() for d in delta.values()], 4))
            for key, value in delta.items():
                changes[key] = changes.get(key, 0)+value
        np.testing.assert_allclose(changes["immediate"]+changes["prior_input"], changes["total_mlp"])
        for name, v in changes.items():
            print(split, name, "win", effect(v[:, 0], q), "source", effect(v[:, 1], q),
                  "net hits summed over block comparisons", int(v[:, 1].sum()))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
