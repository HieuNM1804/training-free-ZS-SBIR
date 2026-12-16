"""Bootstrap additive margins by disjoint eighths of the singular spectrum."""
import numpy as np
from experiments.ext1_visual_error_audit.details import load, ci, cluster


def main():
    a,m = load("weight-diagnostic")
    z,ref = load("zero")
    d,_ = load("head-accounting")
    for k in ("class_id","source_id"):
        np.testing.assert_array_equal(a[k],z[k])
    assert m["inputs"]==ref["tensors"] and m["checkpoint"]==ref["checkpoint"]
    assert a["sv"].shape==(512,) and np.all(np.diff(a["sv"]) <= 0)
    loss = a["stats"][:,0]
    np.testing.assert_allclose(loss,1-z["ap_p"][:,0],rtol=0,atol=1e-6)
    x = a["stats"][:,1:].reshape(len(loss),4,8)
    np.testing.assert_allclose(x.sum(2),d["total"],atol=5e-6,rtol=0)
    cond = a["sv"][0]/a["sv"][-1]
    print("condition",cond,"mean singular value per eighth",a["sv"].reshape(8,64).mean(1).round(3))
    print("sketch and gallery energy by eighth",
          np.stack((a["query_energy"],a["photo_energy"])).round(4))
    for i,label in enumerate(("different class", "class", "source", "inversion")):
        y = x[:,i,:]
        b = cluster(np.column_stack((y,y.sum(1))),a["class_id"])
        shares = b[:,:8]/b[:,8:9]
        print(label,y.mean(0).round(6))
        print("shares", (100*y.mean(0)/y.sum(1).mean()).round(2),
              "highest gain eighth CI", ci(100*shares)[0].round(2))


if __name__=="__main__":
    main()
