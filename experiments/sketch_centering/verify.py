"""Post-scoring regressions and within-source controls on the original query order."""

import numpy as np

from experiments.static_patch_read.verify import DIR as OLD,ROOT,SPLITS,sha,read,effect

DIR = ROOT/"docs/results/sketch-centering/results"


def demean(x,groups):
    _,g = np.unique(groups,return_inverse=True)
    g = g.reshape(-1)
    return x-(np.bincount(g,weights=x)/np.bincount(g))[g]


def slope(x,y,classes,groups,control=None):
    # Absorb group means before projection. Each group belongs to exactly one class.
    # Resample entire classes and refit including the spread control in every draw.
    x,y = demean(x,groups),demean(y,groups)
    z = demean(control,groups) if control is not None else np.zeros_like(x)
    sums = np.stack([np.bincount(classes,weights=t) for t in (x*x,x*y,z*z,x*z,z*y)],1)
    rng = np.random.default_rng(42)
    idx = rng.integers(len(sums),size=(5000,len(sums)))
    b = np.concatenate((sums.sum(0,keepdims=True),sums[idx].sum(1)))
    xx,xy,zz,xz,zy = b.T
    if control is not None:
        xx = xx-xz*xz/zz
        xy = xy-xz*zy/zz
    assert (xx>0).all()
    coef = xy/xx
    return np.round([coef[0],*np.quantile(coef[1:],[.025,.975])],5)


def check(s):
    file = DIR/f"centering-{s}.json"
    m,old = read(file),read(OLD/f"full-{s}.json")
    assert m["device"]=="Tesla T4" and m["branch"]=="research/sketch-centering"
    assert m["commit"]=="8f3caf331a2800da0c98b4504edc6c4501e9be3e" and m["seed"]==42
    assert m["npz_sha256"]==sha(file.with_suffix(".npz"))
    for k in ("queries","photos","classes","coverage","split"):
        assert m[k]==old[k]
    for k,h in m["sources"].items():
        assert h==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(file.with_suffix(".npz")) as a,np.load(OLD/f"full-{s}.npz") as b:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
        src,q = a["source_id"],a["class_id"]
        for role,n in (("sketch",m["queries"]),("photo",m["photos"])):
            z = a[role]
            assert z.shape==(n,8) and np.isfinite(z).all()
            np.testing.assert_allclose(z[:,0]**2+z[:,1]**2,z[:,2]**2,atol=1e-10)
            np.testing.assert_allclose(z[:,2]**2+z[:,3]**2,z[:,4]**2,atol=1e-10)
            assert (z[:,5]>=1-1e-8).all() and (z[:,5]<=49+1e-8).all()
            assert ((z[:,6]==0)==(z[:,7]==1)).all()
            print(s,role,"means",np.round(z.mean(0),5),"flat",z[:,7].sum())
        x,w = a["sketch"][:,2],a["sketch"][:,3]
        print(s,"distinct sources",len(np.unique(src)),"queries with redraws",(np.bincount(src)[src]>1).sum())
        assert len(set(zip(src,q)))==len(np.unique(src))
        for label in ("visual_","combined_"):
            u,v = (b[label+k].astype(float) for k in ("conditional","static"))
            for name,y in (("AP",v[:,0]-u[:,0]),("source",(v[:,-2]<11).astype(float)-(u[:,-2]<11)),
                           ("hit",(v[:,1]>0).astype(float)-(u[:,1]>0))):
                print(s,label,name,"within source",slope(x,100*y,q,src),
                      "within source + spread",slope(x,100*y,q,src,w),
                      "within class + spread",slope(x,100*y,q,q,w))
                if name=="AP":
                    for off in (False,True):
                        take = (x>=1)==off
                        print(s,label,"offset >=1",off,take.sum(),effect(y[take],q[take]))
                    print(s,label,"spread within source",slope(w,100*y,q,src,x))


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
