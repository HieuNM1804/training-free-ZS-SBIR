"""Descriptive cross-head accounting for exact Ext-1 rank errors."""
import numpy as np
from experiments.ext1_visual_error_audit.details import load, cluster, ci


def main():
    u,m = load("head-accounting")
    orig, info = load("zero")
    for k in ("source_id","class_id"):
        np.testing.assert_array_equal(u[k],orig[k])
    assert {e["role"]:e["input"] for e in m["cache"]}==info["tensors"]
    np.testing.assert_allclose(u["loss"], 1-orig["ap_p"][:,0],rtol=0,atol=1e-6)
    full = u["total"].astype(float)
    assert full.shape==(14179,4)
    for k in ("row","col"):
        np.testing.assert_allclose(u[k].sum(2),full,atol=4e-6,rtol=0)
    diag = u["diagonal"].sum(2)
    off = full-diag
    denom = np.ones_like(full)
    denom[:,3] = u["loss"]
    labels = u["class_id"]
    for k, part in (("full",full),("same head",diag),("different heads",off)):
        packed = cluster(np.column_stack((part,denom)),labels)
        print(k,"macro (plus AP-weighted last column)",np.column_stack(
            (part.mean(0)/denom.mean(0),ci(packed[:,:4]/packed[:,4:]))).round(6))
    def contrast_shares(part):
        frac = part.sum(0)/full.sum(0)
        return np.array([frac[1],frac[3],frac[1]-frac[3]])
    point = contrast_shares(off)
    v = cluster(np.column_stack((off,full)),labels)
    f = v[:,:4]/v[:,4:]
    print("off-diagonal class / inversion / difference, % and 95% CI",
          (100*np.column_stack((point,ci(np.stack((f[:,1],f[:,3],f[:,1]-f[:,3]),1))))).round(3))
    by_cls = []
    for c in np.unique(labels):
        take = labels != c
        frac = off[take].sum(0)/full[take].sum(0)
        by_cls.append(100*(frac[1]-frac[3]))
    print("omitting one class, difference range", np.min(by_cls), np.max(by_cls))
    for role in ("sketch","photo"):
        mag = u[role+"_component_norm"]
        print(role, "sum squared head norms (full norm=1)",
              mag.shape, np.mean((mag**2).sum(1)).round(5))
    for name, d in (("diagonal", u["diagonal"]), ("row",u["row"]), ("col",u["col"])):
        print(name,"wrong / other vs wrong / source vs other / inversion")
        print((d.mean(0).T/denom.mean(0)).round(5))


if __name__=="__main__":
    main()
