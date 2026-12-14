"""Validate the spatial contrasts on the original galleries at matched opposite depths."""

import numpy as np

from experiments.photo_context_origin.verify import ROOT, DIR, LABELS, SPLITS, effect, read, sha, readout

PATHS = ("full", "direct", "through", "mean")
ENDS = ("input", "full")


def check(split):
    p = DIR/f"domains-{split}.json"
    old = DIR/f"stack-{split}.json"
    m, ref = read(p), read(old)
    assert m["commit"] == "9492f92d62811464d9e2b82a71806d65079bf561" and m["branch"] == "research/photo-context-origin"
    assert max(m["errors"]) < 1e-4 and len(m["results"]) == 16
    for k in ("split", "device", "queries", "photos", "columns", "classes", "coverage", "seed"):
        assert m[k] == ref[k]
    assert m["anchors"] == 0
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    assert sha(p.with_suffix(".npz")) == m["npz_sha256"]
    assert sha(old.with_suffix(".npz")) == ref["npz_sha256"]
    with np.load(p.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as b, np.load(
            LABELS/f"specificity-{split}.npz") as labels:
        for k in ("class_id", "query_index", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        for k, earlier in [("full", "both"), ("direct", "full_mean"), ("mean", "broadcast")]:
            old_ranks, ranks = b[earlier+"_ranks"], a["input_"+k+"_ranks"]
            print(split, k, "replay deviation", abs(old_ranks-ranks).mean(0), abs(old_ranks-ranks).max(0))
            assert abs(old_ranks-ranks).mean(0).max() < .1
            np.testing.assert_array_equal(old_ranks < 11, ranks < 11)
        q = a["class_id"]
        n = np.bincount(labels["gallery_class"])[q]
        track = {}
        for key, record in m["results"].items():
            track[key] = readout(a, key, n, record, m["photos"])
            ap = a[key+"_ap"].astype(float)
            np.testing.assert_allclose(ap.mean(0)*100, record["ap_p"])
            assert ap.shape == (len(q), 2) and np.isfinite(ap).all()
            assert (ap >= 0).all() and (ap < 1.00001).all()
            track[key] = np.column_stack((track[key], ap))
            print(split, key, "win", round(track[key][:, 0].mean()*100, 4), "top", record["source"],
                  "AP/P", np.round(ap.mean(0)*100, 4))
        def report(name, v):
            print(split, name, "win", effect(v[:, 0], q), "top ten", effect(v[:, 1], q),
                  "margin", effect(v[:, 3], q, scale=1), "AP", effect(v[:, 4], q))
        for fixed in ENDS:
            gains, interactions = [], []
            for target in ("photo", "sketch"):
                both, direct, through, mean = [track[fixed+"_"+k if target == "photo" else k+"_"+fixed]
                                               for k in PATHS]
                gains.append(both-mean)
                interactions.append(both-direct-through+mean)
                report(target+"_"+fixed+"_change", gains[-1])
                report(target+"_"+fixed+"_interaction", interactions[-1])
            report("photo_minus_sketch_"+fixed, gains[0]-gains[1])
            report("interaction_difference_"+fixed, interactions[0]-interactions[1])
        report("original_depth_asymmetry", track["input_full"]-track["full_input"])


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
