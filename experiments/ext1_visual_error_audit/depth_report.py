"""Post-scoring analysis of repeated flat-key uptake on Sketchy Ext-1."""
import numpy as np
from experiments.ext1_visual_error_audit.details import load, ci, cluster


def main():
    base, info = load("zero")
    repeated = {}
    for role in ("sketch", "photo"):
        a, m = load("depth-flat-"+role)
        assert m["seen"] == 0 and m["input"] == info["tensors"][role]
        assert m["role"] == role and m["max_error"] < 1e-6
        v = a["stats"].astype(float)
        assert len(v) == len(base["source_id" if role=="sketch" else "photo_class"])
        assert (v[:,0] >= 0).all() and (v[:,0] <= 49).all()
        valid = (v[:,0] < 49)
        mass = v[valid,2:26:2]
        repeated[role] = v
        print(role, "counts", np.bincount(np.digitize(v[:,0], [1,49]), minlength=3),
              "fraction", v[:,0].mean()/49, "fixed", v[:,-1].mean(),
              "number of groups >1", (v[:,0]>v[:,1]).sum())
        print("block means", mass.mean(0).round(4), "1-11 mean", mass[:,:11].mean())

    t = repeated["sketch"]
    src, c = base["source_id"], base["class_id"]
    ap = base["ap_p"][:,0].astype(float)*100
    _, idx, n = np.unique(src, return_inverse=True, return_counts=True)
    order = np.argsort(idx,kind="stable")
    first = np.r_[0,n.cumsum()[:-1]]
    i,j = np.concatenate([order[lo+np.array(np.triu_indices(k,1)).T]
                          for lo,k in zip(first,n) if k>1]).T
    g = t[:,0]
    use = (g[i]==g[j]) & (g[i]>0) & (g[i]<49)
    i,j = i[use],j[use]
    labels, rev, cnt = np.unique(idx[i],return_inverse=True,return_counts=True)
    classes = c[order[first[labels]]]
    assert (src[i]==src[j]).all() and len(np.unique(classes))==25
    print("equal repeated count",len(i),len(labels))
    incoming = t[:,2:24:2]  # The first eleven blocks generate the patch states.
    all_x = np.column_stack((incoming.mean(1), t[:,-1], incoming))
    signs = np.sign(all_x[i]-all_x[j])
    z = np.zeros((len(labels),all_x.shape[1]))
    np.add.at(z,rev,(ap[i]-ap[j])[:,None]*signs)
    z /= cnt[:,None]
    boot = cluster(z,classes)
    print("mean 1-11, fixed, individual blocks. AP differences at equal flat counts")
    print(np.column_stack((z.mean(0),ci(boot))).round(3))
    # Simultaneous class-bootstrap uncertainty on eleven exploratory layer contrasts.
    maxabs = np.quantile(np.abs(boot[:,2:]-z.mean(0)[2:]).max(1),.95)
    print("simultaneous half-width", round(maxabs,3))
    print("early and fixed disagree", int((signs[:,0]*signs[:,1]<0).sum()))
    u, m = load("support")
    assert m["inputs"] == info["tensors"]
    gap = u["sketch"][:,m["features"].index("attention_minus_edge_support")]
    late = signs[:,-1]
    final = signs[:,1]
    geo = np.sign(gap[i]-gap[j])
    for label,take in (("opposes fixed", late*final<0),("opposes gap", late*geo<0),
                       ("opposes both",(late*geo<0)&(late*final<0))):
        ids, rev, count = np.unique(idx[i[take]], return_inverse=True, return_counts=True)
        z = np.bincount(rev,weights=((ap[i]-ap[j])*late)[take])/count
        cls = c[order[first[ids]]]
        assert len(np.unique(cls))==25
        print(label,len(rev),len(ids),round(z.mean(),4),ci(cluster(z[:,None],cls))[0].round(4))


if __name__ == "__main__":
    main()
