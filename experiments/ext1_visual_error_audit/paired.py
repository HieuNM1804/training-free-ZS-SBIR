"""Ext-1 post-ranking sensitivity checks, no fitting and no score changes."""
import numpy as np
from experiments.ext1_visual_error_audit.details import load, cluster, ci, sha, ROOT


def paired():
    a, meta = load("zero")
    z, extra = load("spatial")
    assert extra["inputs"] == meta["tensors"]
    route, routing = load("support")
    assert routing["inputs"] == meta["tensors"]
    assert sha(ROOT/"experiments/ext1_visual_error_audit/support.py") == routing["code"]
    assert len(route["photo"]) == len(a["photo_class"]) and len(route["sketch"]) == len(a["source_id"])
    print("support features", routing["features"])
    for modality in ("sketch", "photo"):
        print(modality, "mean", route[modality].mean(0).round(4), "flat",
              int((route[modality][:, 0] == 1).sum()))
    for key in ("source_id", "class_id"):
        np.testing.assert_array_equal(a[key], z[key])
    s, c = a["source_id"], a["class_id"]
    cost = a["loss"].sum(1)*100
    for name in ("zero", "recorded"):
        u = load(name)[0]
        w = u["loss"].sum(1)*100
        for i, j in ((2, 1), (1, 0), (0, 3)):
            v = w[:, i:i+1] - w[:, j:j+1]
            print(name, "gap", i, j, round(v.mean(), 4), ci(cluster(v, u["class_id"])).round(4))
    groups, idx, n = np.unique(s, return_inverse=True, return_counts=True)
    order = idx.argsort(kind="stable")
    starts = np.r_[0, np.cumsum(n)]
    pairs = np.concatenate([order[starts[t] + np.array(np.triu_indices(k, 1)).T]
                            for t, k in enumerate(n) if k > 1])
    i, j = pairs.T
    assert np.all(s[i] == s[j]) and np.all(c[i] == c[j]) and np.all(i != j)
    # Positive directions are more edge energy, less attention spread,
    # more head disagreement, and a smaller edge-scale mismatch to the source.
    names = ("edge_mass", "attn_spread", "head_disagreement", "relative_size")
    x = z["features"][:, [extra["features"].index(t) for t in names]] * [1, -1, 1, -1]
    delta = x[i] - x[j]
    y = np.column_stack((100*a["ap_p"][:, 0].astype(float), -cost[:, [2, 1, 0]]))
    print("pairs", len(i), "sources", len(groups), "classes", len(np.unique(c)))
    # Compare the closest pairs in the other original cues within each source.
    # Average ties. No threshold, regression or AP selection.
    assert np.all(delta != 0)
    ranks = np.zeros_like(x)
    for k in range(4):
        positions = np.lexsort((x[:, k], idx))
        ranks[positions, k] = np.arange(len(s)) - starts[idx[positions]]
    distances = np.abs(ranks[i] - ranks[j])
    allnames = (*names, *routing["features"])
    u = route["sketch"]
    # Exploratory second moment about the centroid of the edge distribution.
    spread = z["features"][:, extra["features"].index("attn_spread")]
    radius = spread**2 + u[:, 7]**2 - (spread - u[:, 8])**2
    allnames = (*allnames, "second_moment_excess")
    u = np.column_stack((u, radius))
    for k in (5, 8, 11):
        print("excess rate", allnames[k+4], (u[:, k] > 0).mean(), "mean", u[:, k].mean())
    delta = np.column_stack([delta, u[i] - u[j]])
    for k, name in enumerate(allnames):
        sign = np.sign(delta[:, k])
        out = (y[i] - y[j]) * sign[:, None]
        # Require the other cues to point the opposite way. Never condition on AP.
        controls = [t for t in range(3) if t != k]
        opposed = (delta[:, controls]*sign[:, None] < 0).all(1)
        dist = distances[:, [t for t in range(4) if t != k]].sum(1)
        best = np.full(len(n), np.inf)
        np.minimum.at(best, idx[i], dist)
        closest = dist == best[idx[i]]
        samples = [("all", sign != 0), ("closest", closest)]
        if k in (5, 9, 10, 12, 15):
            same = delta[:, 4] == 0
            samples.append(("same-flat-count", same))
        if k < 4:
            samples.append(("opposed", opposed))
        for label, keep in samples:
            g, rev, count = np.unique(idx[i[keep]], return_inverse=True, return_counts=True)
            per = np.zeros((len(g), y.shape[1]))
            np.add.at(per, rev, out[keep])
            per /= count[:, None]
            labels = c[order[starts[g]]]
            assert len(np.unique(labels)) == 25
            print(name, label, int(keep.sum()), len(g), np.round(per.mean(0), 4),
                  ci(cluster(per, labels))[0].round(4), "LOCO",
                  np.round([per[labels != t, 0].mean() for t in range(25)], 3).min())


if __name__ == "__main__":
    paired()
