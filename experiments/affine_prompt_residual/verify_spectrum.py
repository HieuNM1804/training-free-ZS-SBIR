"""Verify rank-one prompt geometry and the resulting class-paired statistics."""

import ast
import numpy as np

from experiments.affine_prompt_residual.verify import DIR, PREVIOUS, ROOT, SPLITS, read, sha, effect


def check(s):
    f,b = [DIR/f"{tag}-{s}.npz" for tag in ("spectrum","full")]
    m,prior = [read(p.with_suffix(".json")) for p in (f,b)]
    assert sha(f)==m["npz_sha256"] and sha(b)==prior["npz_sha256"]
    assert m["commit"]=="b0d24aaa67fbd02ad406bd3e95ada5c91be303ec"
    for k in ("branch","classes","queries","photos","coverage","device","seed","text","split"):
        assert m[k]==prior[k]
    script = "experiments/affine_prompt_residual/spectrum.py"
    tree = ast.parse((ROOT/script).read_bytes())
    plan, = [ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign)
             and isinstance(x.targets[0],ast.Name) and x.targets[0].id=="PLAN"]
    assert m["plan"]==plan and max(m["errors"])<1e-6
    assert m["keys"]==["original","specific","swap_axes","hold_axes","center_original","center_specific",
                       "swap_mean","swap_residual"]
    for k,h in m["sources"].items():
        assert h==(prior["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(f) as a,np.load(b) as full,np.load(PREVIOUS/"text.npz") as text:
        for k in ("class_id","source_id","query_index"):
            np.testing.assert_array_equal(a[k],full[k])
        c = a["class_id"]
        assert all(np.isfinite(a[k]).all() for k in a.files)
        overlap,angle = a["overlap"],a["cosines"]
        p = a["powers"]
        np.testing.assert_allclose(p[:,0]+p[:,1],p[:,2],atol=1e-10)
        np.testing.assert_allclose(overlap,overlap.T,atol=1e-10)
        np.testing.assert_allclose(overlap.diagonal(),4,atol=1e-10)
        np.testing.assert_allclose((angle**2).sum(1),overlap[0],atol=1e-10)
        np.testing.assert_allclose(overlap[0],overlap[3],atol=1e-10)
        np.testing.assert_allclose(overlap[1],overlap[2],atol=1e-10)
        assert (a["mean_coverage"]>=0).all() and (a["mean_coverage"]<=1+1e-12).all()
        np.testing.assert_allclose(p[0,0]/p[0,2],text["power"][-1,1,0,:,0].sum()/
                                   text["power"][-1,0,0,:,0].sum(),atol=1e-5)
        print(s,"mean power",p[:,0]/p[:,2],"mean coverage",a["mean_coverage"].diagonal(),
              "energy lost from original",np.round(4-overlap[0],5))
        print(s,"singular values",np.round(a["raw_singular"],5),"cosines",np.round(angle[1],5))
        cos = a["query_cos"]
        np.testing.assert_allclose(cos.diagonal(axis1=1,axis2=2),1.,atol=3e-6)
        print(s,"query dot",np.round(cos[:,0].mean(0,dtype=float),6))
        v = {}
        for k in m["keys"]:
            x = a[k].astype(float)
            r = m["results"][k]
            assert x.shape==(len(c),9)
            np.testing.assert_allclose(100*x[:,:2].mean(0),r["ap_p"])
            np.testing.assert_allclose(x[:,5].mean(),r["win"])
            assert (x[:,7]<11).sum()==r["source"] and (x[:,1]==0).sum()==r["misses"]
            v[k] = x[:,0]
            print(s,k,np.round(r["ap_p"],6),r["misses"])
        for k,t in (("original","canonical_b1"),("specific","specific_b1")):
            diff = abs(a[k][:,:2].astype(float)-full[t][:,:2])
            assert diff.mean(0).max()<2e-5 and diff.max()<.010001
        u,z,y,x = [v[k] for k in m["keys"][:4]]
        axes = .5*(y-u+z-x)
        names = .5*(x-u+z-y)
        np.testing.assert_allclose(axes+names,z-u,atol=1e-10)
        print(s,"delta",effect(z-u,c),"space",effect(axes,c),"names",effect(names,c))
        for key in m["keys"][4:]:
            print(s,"over original",key,effect(v[key]-u,c))
        h3 = axes.mean()*(z-u).mean()>0 and abs(axes.mean())>.5*abs((z-u).mean())
        print(s,"H1 H2 H3",a["mean_coverage"][0,0]>.9,overlap[0,6]<overlap[0,7],h3)


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
