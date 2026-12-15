"""Check equal source weights, transposition invariants and changes in win direction."""

import ast
import numpy as np

from experiments.conditional_noun_concentration.verify import DIR, ROOT, REVERSE, SPLITS, read, sha, effect


def check(split):
    f = DIR/f"reciprocal-{split}.npz"
    base = DIR/f"collision-{split}.npz"
    old = REVERSE/f"donors-{split}.npz"
    m,a,b = [read(path.with_suffix(".json")) for path in (f,base,old)]
    assert m["commit"]=="f1f57f5a3040ce28c40325eac49ecb9e78b286b3"
    for path,record in zip((f,base,old),(m,a,b),strict=True):
        assert sha(path)==record["npz_sha256"]
    for k in ("seed","device","branch","bank","anchors","encoder_commit","split","classes","queries",
              "photos","coverage","laws","plan","tensors"):
        assert m[k]==a[k]
    script = "experiments/conditional_noun_concentration/reciprocal.py"
    module = "tf_sbir/reciprocal_word_decomposition.py"
    assert m["sources"]=={**a["sources"],script:sha(ROOT/script),module:sha(ROOT/module)}
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign)
             and isinstance(x.targets[0],ast.Name) and x.targets[0].id=="PLAN"]
    assert plan==m["design"] and m["groups"]==["same","different"]
    assert m["keys"]==["w","collision","relative","photo","ccenter","b1","geometry","own","replicate"]
    assert m["fields"]==["forward","reverse","assign","row_gap","column_gap","mean_square","common_square",
                         "sketch_square","product","lead","lost","neutral_tie"]
    with np.load(f) as z,np.load(base) as d,np.load(old) as r:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(z[k],d[k])
            np.testing.assert_array_equal(z[k],r[k])
        src,first,inv,n = np.unique(z["source_id"],return_index=True,return_inverse=True,return_counts=True)
        c = z["class_id"][first]
        assert (np.bincount(c)==100).all()
        y = {}
        def pool(v):
            h = np.zeros((len(src),*v.shape[1:]),dtype=float)
            np.add.at(h,inv,v)
            return h/n[:,None,None]
        for k in m["keys"]:
            x = z[k].astype(float)
            assert x.shape==(len(inv),2,12) and np.isfinite(x).all()
            assert x[:,:,:3].min()>=0 and x[:,:,:3].max()<=1
            np.testing.assert_allclose(x[:,:,9]-x[:,:,10],x[:,:,1]-x[:,:,0],atol=2e-7)
            assert (x[:,:,5:8]>=0).all()
            assert (x[:,:,8]**2<=x[:,:,6]*x[:,:,7]+1e-8).all()
            name = "concentration" if k=="collision" else k
            if name in d:
                difference = abs(x[:,0,0]-d[name][:,9])
                assert difference.mean()<2e-5, (k,difference.mean())
            if k in ("w","collision","b1"):
                reverse = (1-r["diversity"][:,5:7] if k=="collision" else r[{"w":"word","b1":"b1"}[k]][:,5:7])
                diff = abs(x[:,:,1]-reverse)
                assert diff.mean()<2e-5,(k,diff.mean())
            y[k] = pool(x)
            mean = y[k].mean(0)
            np.testing.assert_allclose(mean[:,3],mean[:,4],atol=3e-8,rtol=1e-6)
            print(split,k,"within / cross",np.round(mean[:,:3]*100,5).flatten(),
                  "mean margin",np.round(mean[:,3],6),"E signal/photo/sketch",np.round(mean[1,5:8],7))
        for k in ("relative","ccenter"):
            np.testing.assert_allclose(y[k][:,:,1],y["collision"][:,:,1],atol=1e-7)
        np.testing.assert_allclose(y["photo"][:,:,1:3],.5)
        a = y["collision"][:,1]
        gap = a[:,1]-a[:,0]
        delta = a[:,6]-a[:,7]
        print(split,"gap",effect(gap,c),"Ephoto - Esketch",effect(delta,c,scale=1),
              "lead/lost",100*a[:,9:11].mean(0))
        for k in ("relative","ccenter","w","b1","own","replicate"):
            x = y[k][:,1]
            print(split,k,"asymmetry",effect(x[:,1]-x[:,0],c),"forward gain",effect(x[:,0]-a[:,0],c))
        for k in ("collision","relative"):
            print(split,k,"change in competitor panel",
                  effect(y[k][:,1,0]-pool(d["concentration" if k=="collision" else k][:,None,11:12])[:,0,0],c))
        h3 = abs((y["relative"][:,1,1]-y["relative"][:,1,0]).mean())<abs(gap.mean())
        return tuple(map(bool,(gap.mean()>0,delta.mean()>0,h3)))


if __name__=="__main__":
    print("reciprocal H1 H2 H3",[check(s) for s in SPLITS[:2]])
