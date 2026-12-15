"""Reconstruct paired effects from all four ways to choose rank order and masses."""

import numpy as np

from experiments.spatial_evidence_crossover.verify import DIR, ROOT, SPLITS, values, effect, read, sha


def check_meta(split, step, module, commit):
    old = DIR/f"probe-{split}.npz"
    path = DIR/f"{step}-{split}.npz"
    meta, earlier = [read(f.with_suffix(".json")) for f in (path, old)]
    assert meta["commit"]==commit and meta["npz_sha256"]==sha(path)
    assert sha(old)==earlier["npz_sha256"] and earlier["commit"]=="077dd73c61ecc3401fdb1b0cb1feadf251db62b6"
    for k in ("tensors", "encoder_commit", "seed", "device", "anchors", "bank", "coverage",
              "queries", "photos", "classes", "branch", "laws", "plan", "split"):
        assert meta[k]==earlier[k], k
    script, model = f"experiments/spatial_evidence_crossover/{step}.py", f"tf_sbir/{module}.py"
    assert meta["sources"]=={**earlier["sources"],script:sha(ROOT/script),model:sha(ROOT/model)}
    design = values(ROOT/script)
    assert meta["test"]==design["PLAN"] and meta["columns"]==list(design["COLUMNS"])
    assert meta["keys"]==list(values(ROOT/model)["KEYS"])
    with np.load(path) as a, np.load(old) as b:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
        gl = b["photo_class"]
        src_count = np.bincount(gl[np.unique(a["source_id"])])
        assert (src_count==100).all()
        rows = {k:a[k].astype(float) for k in meta["keys"]}
        c = a["class_id"]
        for key, x in rows.items():
            assert x.shape==(len(c),len(meta["columns"])) and np.isfinite(x).all()
            assert (x[:,2:5]>=0).all() and (x[:,2:5]<=1).all()
            count = np.bincount(gl)[c]-1
            np.testing.assert_allclose(x[:,3], (99*x[:,2]+(count-99)*x[:,4])/count,atol=2e-7)
            np.testing.assert_allclose(198*x[:,2],np.rint(198*x[:,2]),atol=2e-5,rtol=0)
    return rows,c


def check(split):
    z,c = check_meta(split,"rank","spatial_rank_exchange","13200b79ba6ecede94b8d2907a80599da8348ac1")
    with np.load(DIR/f"probe-{split}.npz") as p, np.load(DIR/f"rank-{split}.npz") as a:
        for key, tag in (("pp","sketch"),("yy","photo")):
            np.testing.assert_allclose(z[key],p[tag][:,[0,3,4,2,6]],atol=2e-6)
        amp = a["strength"][a["source_id"]]
        assert amp.min()>=0 and amp.max()<=1.00001
        np.testing.assert_allclose(z["linear"][:,0],z["direction"][:,0]*amp,atol=1e-6)
        assert (abs(z["direction"][:,0])<=z["radius"][:,0]+1e-6).all()
        ok = a["agree"][:,0]
        np.testing.assert_allclose(z["top_y"][ok,0],z["top_p"][ok,0],atol=1e-6)
        print(split,"same winning name",a["agree"].mean(0), "mean strength",a["strength"].mean())
    for key, x in z.items():
        print(split,key,np.round(x.mean(0)*100,4))
    h1 = []
    for suffix in ("","_native"):
        pp,py,yp,yy = (z[tag+suffix][:,2] for tag in ("pp","py","yp","yy"))
        order = ((yp-pp)+(yy-py))/2
        spectrum = ((py-pp)+(yy-yp))/2
        np.testing.assert_allclose(order+spectrum,yy-pp)
        print(split,"factor",suffix,"order",effect(order,c),"mass",effect(spectrum,c),
              "order - mass",effect(order-spectrum,c),"interaction",effect(yy-yp-py+pp,c))
        h1.append(order.mean()>spectrum.mean())
    h2 = []
    for tag in ("uniform","radius","top_y","linear","direction"):
        delta = z["yy"][:,2]-z[tag][:,2]
        print(split,"yy vs",tag,effect(delta,c))
        if tag in ("uniform","radius","top_y"):
            h2.append(delta.mean()>0)
    retention = ((z["linear"][:,2]-.5).mean()/(z["yy"][:,2]-.5).mean())
    print(split,"retention",retention)
    return all(h1),all(h2),bool(retention>=.95)


if __name__=="__main__":
    print("rank H1 H2 H3",[check(s) for s in SPLITS[:2]])
