"""Audit diagnostic word, spatial and class interventions after retrieval."""

import ast
import numpy as np

from experiments.endpoint_rotation_average.verify import DIR, SPLITS, ROOT, effect, metadata, read, sha


def check(split):
    f = DIR/f"donors-{split}.npz"
    m = read(f.with_suffix(".json"))
    old,ref = metadata(split)
    assert sha(f)==m["npz_sha256"] and m["commit"]=="762d0a25d72d4f5c16ebafaed7f9eb4894ffead9"
    script = "experiments/endpoint_rotation_average/donors.py"
    module = "tf_sbir/endpoint_sketch_exchange.py"
    for k in ("seed","tensors","coverage","split","classes","queries","photos","encoder_commit","branch",
              "bank","anchors","capture_commit","matrix_sha256","device","matrix_replay"):
        assert m[k]==old[k],k
    assert m["sources"]=={**old["sources"],script:sha(ROOT/script),module:sha(ROOT/module)}
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign)
             and isinstance(x.targets[0],ast.Name) and x.targets[0].id=="PLAN"]
    assert plan==m["design"] and m["discrepancy"]<1e-6
    assert m["fields"]==["own","redraw","peer","different","redraw_win","peer_win","different_win"]
    assert m["keys"]==["conditional","unconditional","direction","joint","word","detail","energy",
                      "invariant","b1","cosine","shuffled","shuffled_detail","native","diversity"]
    oldpairs = DIR/f"pairs-{split}.npz"
    assert sha(oldpairs)==read(oldpairs.with_suffix(".json"))["npz_sha256"]
    with np.load(f) as a,np.load(ref) as b,np.load(oldpairs) as x:
        src,c = a["source_id"],a["class_id"]
        valid = np.bincount(src)[src]>1
        for k in ("class_id","source_id","query_index"):
            np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(a[k],x[k])
        z = {k:a[k].astype(float) for k in m["keys"]}
        for name,v in z.items():
            assert v.shape==(len(c),7) and np.isfinite(v).all()
            assert (v[~valid][:,[1,4]]==0).all()
            assert ((v[:,4:]>=0)&(v[:,4:]<=1)).all()
        for k in ("conditional","detail"):
            np.testing.assert_allclose(z[k][:,0],b["raw_word"][:,0],atol=2e-6)
        np.testing.assert_allclose(z["energy"][:,0],3*b["raw_word"][:,0]-2*b["word"][:,0],atol=2e-6)
        np.testing.assert_allclose(z["invariant"][:,0],b["raw_word"][:,0]-b["residual"][:,0],atol=2e-6)
        np.testing.assert_allclose(z["conditional"][:,0]*z["word"][:,0],z["joint"][:,0],atol=2e-6)
        for k,col in (("conditional",1),("detail",2)):
            np.testing.assert_allclose(z[k][:,2],x["other_locked"][:,col],atol=2e-6)
            np.testing.assert_allclose(z[k][:,1],x["redraw_locked"][:,col],atol=2e-6)
        np.testing.assert_allclose(z["unconditional"][:,2],x["other_uniform"][:,1],atol=2e-6)
        np.testing.assert_allclose(z["shuffled"][:,2],x["other_shuffled"][:,1],atol=2e-6)
        print(split,"n",len(c),valid.sum())
        for k,v in z.items():
            w = np.array([v[valid,4].mean(),v[:,5].mean(),v[:,6].mean()])
            score = np.array([v[:,0].mean(),v[valid,1].mean(),v[:,2].mean(),v[:,3].mean()])
            print(split,k,"win",np.round(100*w,4),"means",np.round(score,6),
                  "other - peer",effect(v[:,6]-v[:,5],c))
        h1 = []
        for k in ("word","b1"):
            d = (z[k][:,6]-2*z[k][:,5]+z[k][:,4])[valid]
            print(split,k,"between over within",effect(d,c[valid]))
            h1.append(d.mean()>0)
        def between(k):
            return z[k][:,6]-z[k][:,5]
        delta = between("conditional")-between("detail")
        stronger = between("conditional")-between("shuffled")
        print(split,"conditional vs detail",effect(delta,c),"over shuffled",effect(stronger,c),
              "other class directly",effect(z["conditional"][:,6]-z["shuffled"][:,6],c))
        for k in ("conditional","detail","word","b1","unconditional","shuffled"):
            print(split,k,"peer vs redraw",effect((z[k][:,5]-z[k][:,4])[valid],c[valid]),
                  "peer change",effect(z[k][:,0]-z[k][:,2],c))
        return all(h1),bool(between("conditional").mean()>0 and delta.mean()>0),bool(stronger.mean()>0)


if __name__=="__main__":
    print("donor H1 H2 H3",[check(s) for s in SPLITS[:2]])
