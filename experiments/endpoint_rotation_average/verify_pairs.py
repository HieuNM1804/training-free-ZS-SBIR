"""Separate interaction, common preference and word-detail binding."""

import ast
import numpy as np

from experiments.endpoint_rotation_average.verify import DIR, SPLITS, ROOT, effect, metadata, sha, read


def audit(split):
    file = DIR/f"pairs-{split}.npz"
    m = read(file.with_suffix(".json"))
    old,previous = metadata(split)
    assert m["commit"]=="cacc62b7c2f888771f34e1e0a10d1588fd10a105" and m["npz_sha256"]==sha(file)
    for k in ("seed","tensors","coverage","split","classes","queries","photos","encoder_commit","branch",
              "bank","anchors","capture_commit","matrix_sha256","device","matrix_replay"):
        assert m[k]==old[k],k
    script = "experiments/endpoint_rotation_average/pairs.py"
    module = "tf_sbir/endpoint_rotation_pairs.py"
    assert m["sources"]=={**old["sources"],script:sha(ROOT/script),module:sha(ROOT/module)}
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign)
             and isinstance(x.targets[0],ast.Name) and x.targets[0].id=="PLAN"]
    assert m["design"]==plan and m["arms"]==["locked","native","uniform","shuffled"]
    assert m["keys"]==old["keys"]+["energy","locked","locked_residual"]
    assert m["fields"]==["margin","individual","assignment","both","same_choice","neither",
                         "common_square","matched_square","ties"]
    assert m["cross"]==["self","words","detail","both","word_change","detail_change",
                        "interaction","association","choice","choice_swapped","self_only"]
    with np.load(file) as a, np.load(previous) as b:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
        labels,src = a["class_id"],a["source_id"]
        _,first,inverse,count = np.unique(src,return_index=True,return_inverse=True,return_counts=True)
        n = count[inverse]
        assert (np.bincount(labels[first])==100).all()
        across = int((np.bincount(labels)[labels]-n).sum())
        same = int((n-1).sum())
        print(split,"ordered counts",across,same,"redraw eligible",int((n>1).sum()))
        paired = {k:a[k].astype(float) for k in m["keys"]}
        for k,v in paired.items():
            assert v.shape==(len(labels),9) and np.isfinite(v).all()
            assert (v[:,1:]>=0).all() and (v[:,1:6]<=1).all() and (v[:,8]<=1).all()
            np.testing.assert_allclose(v[:,3:6].sum(1),1,atol=2e-7)
            assert (v[:,2]+2e-7>=v[:,3]).all() and (v[:,2]<=v[:,3]+v[:,4]+2e-7).all()
            if k in old["keys"]:
                err = abs(v[:,1]-b[k][:,2])
                assert err.mean()<2e-5, (k,err.mean(),err.max())
                np.testing.assert_allclose(v[:,0],b[k][:,0]-b[k][:,1],atol=3e-6)
            source_means = np.bincount(inverse,weights=v[:,1])/count
            np.testing.assert_allclose(source_means.mean(),((v[:,3]+.5*v[:,4])/n).sum()/len(count),atol=2e-7)
            shared = v[:,6].mean()/(v[:,6]+v[:,7]).mean()
            print(split,k,"individual bijection both same neither",np.round(v[:,1:6].mean(0)*100,4),
                  "common%",round(100*shared,4),"assignment gain",effect(v[:,2]-.5,labels))
        z = paired["residual"][:,2]
        d = z-paired["scrambled"][:,2]
        print(split,"assignment vs scramble",effect(d,labels))
        h1 = z.mean()>.5 and d.mean()>0
        t = paired["locked_residual"]-paired["locked"]
        print(split,"locked change",*[effect(t[:,i],labels) for i in (1,2,3,4,5)])
        record = {}
        for tag in ("other","redraw"):
            mask = (n>1) if tag=="redraw" else np.ones(len(n),dtype=bool)
            for arm in m["arms"]:
                v = a[tag+"_"+arm].astype(float)
                assert v.shape==(len(labels),11) and np.isfinite(v).all()
                assert (v[~mask]==0).all()
                v,l = v[mask],labels[mask]
                for j,k in ((4,1),(5,2)):
                    np.testing.assert_allclose(v[:,j],v[:,0]-v[:,k],atol=2e-7)
                np.testing.assert_allclose(v[:,6],(v[:,0]-v[:,1]-v[:,2]+v[:,3])/2,atol=2e-7)
                if arm=="locked":
                    np.testing.assert_allclose(v[:,0],b["raw_word"][mask,0],atol=2e-6)
                    if tag=="other":
                        err = abs(v[:,8]-paired["raw_word"][:,2])
                        assert err.mean()<2e-5,(err.mean(),err.max())
                if tag=="redraw":
                    np.testing.assert_allclose(v[:,8:10],.5)
                    np.testing.assert_allclose(v[:,4].mean(),v[:,6].mean(),atol=1e-7)
                print(split,tag,arm,"interaction",effect(v[:,6],l),
                      "association",effect(v[:,7]-.5,l),"assign own/swapped",np.round(v[:,8:10].mean(0)*100,5),
                      "assign change",effect(v[:,8]-v[:,9],l))
                if arm=="locked":
                    record[tag] = v
                    print(split,tag,"swap words",effect(v[:,4],l),"swap detail",effect(v[:,5],l))
        h2 = all(v[:,7].mean()>.5 for v in record.values())
        h3 = record["other"][:,8].mean()>record["other"][:,9].mean()
        return tuple(map(bool,(h1,h2,h3)))


if __name__=="__main__":
    print("crossed H1 H2 H3",[audit(s) for s in SPLITS[:2]])
