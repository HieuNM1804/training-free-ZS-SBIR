"""Fixed paired gate, run only after inference. A class is a bootstrap cluster."""
import sys
import numpy as np
from experiments.ext1_visual_error_audit.details import load, cluster, ci, DIR, sha


def baseline(stem):
    with np.load(DIR/(stem+".npz"), allow_pickle=False) as f:
        return {k:f[k] for k in ("ap_p","query_index","class_id","source_id","photo_class")}


def check(tag):
    z, r = baseline("zero"), baseline("recorded")
    a, meta = load("mvp-"+tag)
    assert meta["seen"] == 0 and meta["name"] == tag
    assert meta["reference"] == sha(DIR/"zero.npz")
    for source in (z, r):
        assert source["ap_p"].shape == a["ap_p"].shape == (14179, 2)
        for k in ("class_id","source_id","photo_class","query_index"):
            np.testing.assert_array_equal(source[k],a[k])
    assert len(a["photo_class"]) == 17100 and np.isfinite(a["ap_p"]).all()
    np.testing.assert_allclose(meta["ap_p"],a["ap_p"].mean(0,dtype=float))
    ap, p100 = a["ap_p"].astype(float).T * 100
    labels = a["class_id"]
    assert len(np.unique(labels)) == 25
    dz, dr = [ap-x["ap_p"][:,0].astype(float)*100 for x in (z,r)]
    boot = cluster(np.stack([ap, dz, dr],1), labels)
    intervals = ci(boot)
    by_class = np.bincount(labels, weights=dz)/np.bincount(labels)
    print(tag, "mAP, P100", ap.mean(), p100.mean(), "CI", intervals[0])
    print("vs zero", dz.mean(), intervals[1], "vs recorded", dr.mean(), intervals[2])
    print("bootstrap >=2 vs recorded", (boot[:,2] >= 2).mean(), "improved classes vs zero",
          int((by_class>0).sum()), "best/worst delta", by_class.max(), by_class.min())
    if tag == "coverage":
        support, attributes = load("support")
        f = attributes["features"]
        m, e, after, nnz, moved = a["support"].T
        for key, vals in (("attention_effective_support",m), ("edge_effective_support",e)):
            np.testing.assert_allclose(support["sketch"][:,f.index(key)],vals,atol=1e-8,rtol=0)
        np.testing.assert_allclose(after,np.minimum(m,e),atol=1e-7,rtol=0)
        assert (nnz >= 1).all() and (nnz <= 49).all() and (moved >= 0).all()
        print("active", int((m>e).sum()), "M E after nonzero moved", a["support"].mean(0))
    gate = ap.mean() >= 71.39 and (intervals[1:,0] > 0).all()
    print("PASS to mechanism control" if gate else "REJECT")
    return gate


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["coverage"]:
        check(tag)
