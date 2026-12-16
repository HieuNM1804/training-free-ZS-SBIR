"""Within-category diagnostics only. All comparisons keep the original gallery."""
import numpy as np
from experiments.ext1_visual_error_audit.details import load, cluster, ci


def main():
    arr,meta = load("source-discrimination")
    print(meta["columns"])
    for tag in ("zero","coverage","detail","fields","multiplicity"):
        q,m = load("zero" if tag=="zero" else "mvp-"+tag)
        assert m["seen"] == 0
        for name in ("class_id","source_id"):
            np.testing.assert_array_equal(arr[name],q[name])
        if tag=="multiplicity":
            assert {t["role"]:t["sha256"] for t in m["frozen"]}==meta["multi"]
        x = arr[tag]
        assert x.shape == (14179,6) and np.isfinite(x).all()
        np.testing.assert_allclose(x[:,2],x[:,0]-x[:,1],rtol=0,atol=1e-10)
        assert np.all(x[:,3:]>=0) and np.all(x[:,3:]<=1) and np.all(x[:,5]>=x[:,4])
        print(tag,"mean",x.mean(0).round(7))
        if tag=="zero":
            continue
        delta = (x-arr["zero"])*[1,1,1,100,100,100]
        interval = ci(cluster(delta,q["class_id"]))
        print("changes and 95 percent intervals",np.column_stack((delta.mean(0),interval)).round(6))


if __name__=="__main__":
    main()
