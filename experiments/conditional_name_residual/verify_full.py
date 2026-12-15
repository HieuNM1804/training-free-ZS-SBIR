"""Recompute the full-data gate, source-disjoint summaries and strong B1 comparison."""

import numpy as np

from experiments.conditional_name_residual.verify import DIR, SPLITS, KEYS, effect, read, sha, check, decision
from experiments.static_patch_read.verify import CANONICAL


def examine(split):
    report = check(split, "full")
    full, pilot = [DIR/f"conditional-{phase}-{split}.npz" for phase in ("full", "pilot")]
    ref = CANONICAL/f"strict-{split}.npz"
    m = read(ref.with_suffix(".json"))
    assert m["npz_sha256"]==sha(ref) and m["coverage"]==read(full.with_suffix(".json"))["coverage"]
    with np.load(full) as a, np.load(pilot) as p, np.load(ref) as baseline:
        for k in ("class_id", "query_index"):
            np.testing.assert_array_equal(a[k], baseline[k])
        ids = p["query_index"]
        for k in ("class_id", "source_id", "query_index"):
            np.testing.assert_array_equal(a[k][ids], p[k])
        for k in KEYS:
            diff = abs(a[k][ids, :2]-p[k][:, :2])
            assert diff.mean(0).max()<2e-5 and diff.max()<.010001
            np.testing.assert_array_equal(a[k][ids, -2]<11, p[k][:, -2]<11)
        mask = ~np.isin(a["source_id"], p["source_id"])
        assert not mask[ids].any()
        x = a["outside"].astype(float)
        q = a["class_id"]
        assert (np.bincount(q[mask])>0).all()
        benefit = x[:, 0]-baseline["B1-601"][:, 0]
        print(split, "strong B1", baseline["B1-601"][:, 0].mean(dtype=float)*100, "gain", effect(benefit, q))
        print(split, "nonpilot sources", int(mask.sum()), len(np.unique(a["source_id"][mask])))
        for k in ("original", "conditional", "centered", "wrong_plane", "wrong_names", "geometry"):
            delta = x-a[k]
            print(split, "nonpilot vs", k, "AP", effect(delta[mask, 0], q[mask]),
                  "win", effect(delta[mask, 5], q[mask]))
        for k in ("conditional", "centered", "wrong_plane", "outside"):
            candidate, base = a[k], a["original"]
            rank = candidate[:, -2]-base[:, -2]
            w = candidate[:, -3]-base[:, -3]
            print(split, k, "rank change within other overall",
                  np.round([w.mean(), (rank-w).mean(), rank.mean()], 3),
                  "up/down/same", sum(rank<0), sum(rank>0), sum(rank==0))
        old = a["original"]
        return report, (x[mask]-old[mask])[:, [0, 5]].mean(0), benefit.mean()*100


def full_decision(rows):
    r, disjoint, gains = zip(*rows, strict=True)
    def mean(key, field):
        return np.mean([s[key][field] for s in r], axis=0)
    gates = dict(each_ap=all(s["outside"]["ap_p"][0]>75 for s in r),
                 b1=min(gains)>=5, disjoint=(np.mean(disjoint, axis=0)>0).all(),
                 each_win=all(s["outside"]["win"]>s["original"]["win"] for s in r),
                 each_source=all(s["outside"]["source"]>=s["original"]["source"] for s in r),
                 no_extra_misses=mean("outside", "misses")<=mean("original", "misses"))
    for k in ("original", "centered", "wrong_plane"):
        gates["ap_"+k] = mean("outside", "ap_p")[0]>mean(k, "ap_p")[0]
        gates["win_"+k] = mean("outside", "win")>mean(k, "win")
    print("mean full AP change", mean("outside", "ap_p")-mean("original", "ap_p"),
          "nonpilot AP and win", 100*np.mean(disjoint, axis=0))
    print("transfer gates", {k:bool(v) for k,v in gates.items()}, "pass", all(gates.values()))
    return all(gates.values())


if __name__=="__main__":
    assert decision([check(split) for split in SPLITS[:2]])
    full_decision([examine(split) for split in SPLITS[:2]])
