"""Fixed paired gate, run only after inference. A class is a bootstrap cluster."""
import sys
import json
import numpy as np
from experiments.ext1_visual_error_audit.details import load, cluster, ci, DIR, sha


def baseline(stem):
    ref = json.loads((DIR/(stem+".json")).read_bytes())
    assert ref["split"] == "sketchy_1" and ref["sha256"] == sha(DIR/(stem+".npz"))
    assert ref["seen"] == (0 if stem == "zero" else 4096)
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
    if tag == "detail":
        frac, valid, cosine = a["projection"].T
        assert len(frac)==17100 and cosine[valid==1].max()<1e-8
        assert (frac>=0).all() and (frac<=1+1e-7).all()
        print("photo projection mean norm fraction, retained unchanged", frac.mean(), int((valid==0).sum()))
    if tag == "fields":
        assert a["sketch_radius"].shape==(14179,) and a["photo_radius"].shape==(17100,)
        assert a["sketch_radius"].min()>0 and a["photo_radius"].min()>0
        assert max(d["max_integral_error"] for d in meta["frozen"]) < 1e-5
        print("number of GPUs",int(a["devices"]))
    if tag == "shift":
        ev = a["eigenvalues"]
        assert ev.shape==(512,) and ev.min()>=0 and np.all(np.diff(ev)>=0)
        np.testing.assert_allclose(ev.mean(),float(a["rho"]),rtol=1e-10)
        assert a["identity_error"]<1e-10
        spectrum,spec = load("weight-diagnostic")
        assert spec["inputs"]==meta["inputs"]
        np.testing.assert_allclose(ev[::-1],spectrum["sv"]**2,rtol=1e-5,atol=1e-12)
        print("average eigenvalue",float(a["rho"]), "response error",float(a["identity_error"]))
    if tag == "cross":
        ev = a["eigenvalues"]
        assert ev.shape==(768,) and np.all(np.diff(ev)>=0)
        assert int((ev>0).sum())==int(a["output_width"])
        assert abs(ev.sum()) < 1e-8 and ev.min() < 0
        assert all(e["max_replay_error"]<1e-5 for e in meta["frozen"])
        print("positive directions", (ev>0).sum(), "extreme eigenvalues",ev.min(),ev.max())
    if tag == "multiplicity":
        for entry in meta["frozen"]:
            data, ident = load("depth-flat-"+entry["role"])
            assert entry["changed"]==int((data["stats"][:,0]>0).sum())
            assert entry["input"]==ident["input"] and entry["identity_error"]<1e-5
            print(entry["role"],entry["changed"],entry["avg_cosine"])
    gate = ap.mean() >= 71.39 and (intervals[1:,0] > 0).all()
    print("PASS to mechanism control" if gate else "REJECT")
    return gate


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["coverage"]:
        check(tag)
