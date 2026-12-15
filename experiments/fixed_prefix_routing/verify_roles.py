"""Connect the exact prompt factorial to logit energy, score margins and retrieval."""

import numpy as np

from experiments.fixed_prefix_routing.verify import DIR, ROOT, read, sha, plan
from experiments.fixed_prefix_routing.verify_replay import SPLITS, effect


def summarize(x):
    """Möbius expansion on three binary factors and equal-order allocation."""
    main = np.stack([x[bit]-x[0] for bit in (4,2,1)])
    pairs = np.stack([x[i+j]-x[i]-x[j]+x[0] for i,j in ((4,2),(4,1),(2,1))])
    triple = x[7]-x[0]-main.sum(0)-pairs.sum(0)
    allocated = main+(pairs[[0,0,1]]+pairs[[1,2,2]])/2+triple/3
    for j,b in enumerate((4,2,1)):
        np.testing.assert_allclose(allocated[j],sum((x[i+b]-x[i])/(6 if i.bit_count()==1 else 3)
                                  for i in range(8) if not i&b),atol=1e-10)
    np.testing.assert_allclose(allocated.sum(0),x[7]-x[0],atol=1e-10)
    return main,pairs,triple,allocated


def check(s):
    path = DIR/f"role-{s}.npz"
    f = DIR/f"explicit-{s}.npz"
    m,n = [read(v.with_suffix(".json")) for v in (path,f)]
    assert m["npz_sha256"]==sha(path) and n["npz_sha256"]==sha(f)
    for key in ("queries","photos","coverage","classes","text","seed","branch","split","device"):
        assert m[key]==n[key]
    assert m["plan"]==plan("roles.py") and m["commit"]=="1e84ef96dfc6ad4290bd999a4bb21b26ba7a9b8a"
    script = "experiments/fixed_prefix_routing/roles.py"
    assert m["sources"]=={**n["sources"],script:sha(ROOT/script)}
    assert m["text"]==sha(DIR/"text.json")
    assert m["keys"]==[f"swap{i}" for i in range(8)]+["same_drawing","same_photo","bank","change_sketch","change_photo"]
    with np.load(path) as a,np.load(f) as ref:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],ref[k])
        labels = a["class_id"]
        np.testing.assert_array_equal(a["photo_class"][a["source_id"]],labels)
        h1 = []
        for role in ("sketch","photo"):
            energy = a[role+"_energy"]
            assert energy.shape==(m["queries" if role=="sketch" else "photos"],4,2)
            np.testing.assert_allclose(energy[:,0],energy[:,1:].sum(1),atol=1e-10)
            e = energy.mean(0)
            assert (e[0]>0).all()
            p = e[1:,0]/e[0,0]
            print(s,role,"centered/raw energy",e[0,0]/e[0,1],"shares",p)
            h1.append(p[2]>.5)
        rows = []
        for k in m["keys"]:
            r = m["results"][k]
            v = a[k].astype(float)
            assert v.shape==(len(labels),13) and np.isfinite(v).all()
            np.testing.assert_allclose(v[:,:2].mean(0)*100,r["ap_p"])
            np.testing.assert_allclose(v[:,5].mean(),r["win"])
            np.testing.assert_allclose(v[:,4],v[:,10],atol=1e-7)
            np.testing.assert_allclose(v[:,2]-v[:,3],v[:,11],atol=1e-7)
            np.testing.assert_allclose(v[:,9]-v[:,10],v[:,12],atol=1e-7)
            assert (v[:,7]<11).sum()==r["source"] and (v[:,1]==0).sum()==r["misses"]
            col = np.column_stack((v[:,0],v[:,1],v[:,5],v[:,7]<11,v[:,1]==0,v[:,11:]))
            rows.append(col)
            print(s,k,"AP P win top10 miss margins",np.round(100*col.mean(0),5),r["source"],r["misses"])
        x = np.stack(rows)
        main,pairs,triple,parts = summarize(x[:8])
        delta = x[7]-x[0]
        for label,y in (("prescribed-reverse",delta),("mass",parts[0]),("allocation",parts[1]),("value",parts[2]),
                        ("value-keys",parts[2]-parts[:2].sum(0)),("both common draws",x[7]-x[8]),
                        ("both common photos",x[7]-x[9]),("paired vs archive",x[7]-x[10]),
                        ("sketch template",.5*(x[11]-x[10]+x[7]-x[12])),
                        ("photo template",.5*(x[12]-x[10]+x[7]-x[11])),
                        ("side interaction",x[7]-x[11]-x[12]+x[10])):
            print(s,label,"AP",effect(y[:,0],labels),"win",effect(y[:,2],labels))
        print(s,"AP main, pairs, triple",np.round(100*main[:,:,0].mean(1),5),
              np.round(100*pairs[:,:,0].mean(1),5),100*triple[:,0].mean())
        print(s,"H1 H2 H3",all(h1),(delta[:,[0,2]].mean(0)>0).all(),
              parts[2,:,0].mean()>parts[:2,:,0].sum(0).mean())


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
