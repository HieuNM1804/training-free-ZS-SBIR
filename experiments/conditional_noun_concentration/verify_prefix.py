"""Verify both AP accounting identities against the unmodified KD-SBIR pilot."""

import ast
import numpy as np

from experiments.conditional_noun_concentration.verify import DIR, ROOT, SPLITS, read, sha, effect


def check(s):
    f,b = (DIR/f"{name}-{s}.npz" for name in ("prefix_v2","change"))
    m,n = (read(v.with_suffix(".json")) for v in (f,b))
    assert sha(f)==m["npz_sha256"] and sha(b)==n["npz_sha256"]==m["reference"]
    assert m["prefix_commit"]=="28e932c6ac2a21cc9175fd3a6025a209e9f66595"
    script = "experiments/conditional_noun_concentration/prefix.py"
    module = "tf_sbir/collision_prefix.py"
    assert m["sources"]=={**n["sources"],script:sha(ROOT/script),module:sha(ROOT/module)}
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(v.value) for v in tree.body if isinstance(v,ast.Assign)
             and isinstance(v.targets[0],ast.Name) and v.targets[0].id=="PLAN"]
    assert m["check"]==plan
    for k in n.keys()-{"npz_sha256","sources"}:
        assert m[k]==n[k]
    assert m["terms"]==["head_supported","head_outside","tail_supported","tail_outside"]
    assert m["parts"]==["old_ap","new_ap","prefix","late","boundary","normalization","old_count",
                        "new_count","prefix_gain","prefix_loss","head_precision_change","direct_change",
                        "old_perfect","new_perfect"]
    first = DIR/f"prefix-{s}.npz"
    preliminary = read(first.with_suffix(".json"))
    assert preliminary["prefix_commit"]=="bee4368d81eae268c2d6354a200e7d916f547cf7"
    assert preliminary["npz_sha256"]==sha(first) and preliminary["reference"]==sha(b)
    with np.load(f) as z,np.load(b) as old,np.load(first) as early:
        for k in ("query_index","source_id","class_id"):
            np.testing.assert_array_equal(z[k],old[k])
        c,bk = z["class_id"],old["brackets"]
        support = bk[:,1,0]>0
        for key in ("release","concentrate"):
            x,g = z[key],z[key+"_groups"]
            assert x.shape==(len(c),14) and g.shape==(len(c),4,7)
            assert np.isfinite(x).all() and np.isfinite(g).all()
            np.testing.assert_array_equal(g[:,[0,2],6],bk[:,1:,0])
            np.testing.assert_array_equal(g[:,:,6].reshape(len(c),2,2).sum(2),bk[:,1:,1])
            np.testing.assert_allclose(x[:,:6],g[:,:,:6].sum(1),atol=1e-10)
            np.testing.assert_allclose(x[:,2:6].sum(1),x[:,11],atol=1e-10)
            np.testing.assert_allclose(x[:,8:10].sum(1)+x[:,5],x[:,11],atol=1e-10)
            np.testing.assert_allclose(x[:,1]-x[:,0],x[:,11],atol=1e-10)
            raw,updated = old["own"].astype(float),old[key].astype(float)
            if s=="sketchy_1":
                assert not x[:,4:6].any()
                np.testing.assert_array_equal(x[:,6],bk[:,0,1])
            else:
                assert not x[:,3].any()
                np.testing.assert_allclose(x[:,6:8]/200,np.stack((raw[:,1],updated[:,1]),1),atol=1e-7)
            expected = np.stack((raw[:,0],updated[:,0],updated[:,1]-raw[:,1]),1)
            err = abs(x[:,[0,1,10]]-expected)
            print(s,key,"replay",err.mean(0),err.max(0))
            assert err.max()<1e-6
            # The rerun only changes how ties for precision are handled.
            assert np.max(abs(x[:,:10]-early[key][:,:10]))<1e-10
            np.testing.assert_allclose(g,early[key+"_groups"],atol=1e-10)
            print(s,key,"P cutoff disagreement",np.count_nonzero(abs(x[:,10]-early[key][:,10])>1e-8))
            print(s,key,"account",np.round(x[:,[0,1,2,3,4,5,8,9,10,11]].mean(0)*100,6))
            print("direct",np.round((g[:,:,1]-g[:,:,0]).mean(0)*100,6))
            term = g[:,:,2:5].sum(2)
            print("prefix by group",np.round(term.mean(0)*100,6),"norm",np.round(g[:,:,5].mean(0)*100,6))
            for name,mask in (("supported",support),("other",~support)):
                print(key,name,int(mask.sum()),"perfect",x[mask,12:14].sum(0),"AP",effect(x[mask,11],c[mask]),
                      "P",effect(x[mask,10],c[mask]),"dAP contribution",effect(x[:,11]*mask,c))
            if key=="release":
                # Separate prefix contribution from AP attributed directly to each hit.
                print("supported head prefix",effect(term[:,0],c),
                      "direct",effect(g[:,0,1]-g[:,0,0],c))
                print("H1 prefix/direct, H2",term[:,0].mean()<=0,(g[:,0,1]-g[:,0,0]).mean()<=0,
                      x[~support,11].mean()<0)


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
