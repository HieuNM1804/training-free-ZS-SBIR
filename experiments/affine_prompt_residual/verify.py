"""Compare the common-shift hypothesis with a matched-length noun substitution."""

import ast

import numpy as np

from experiments.fixed_prefix_routing.verify import DIR as PREVIOUS, ROOT, read, sha
from experiments.fixed_prefix_routing.verify_replay import effect, SPLITS


DIR = ROOT/"docs/results/affine-prompt-residual/results"
KEYS = ["forward","reverse","shared","shared_reverse","specific","specific_reverse",
        "shuffled","shuffled_reverse","scales","scales_reverse","content","content_reverse",
        "common_only","common_reverse"]


def check(s):
    path = DIR/f"shift-{s}.npz"
    ref = PREVIOUS/f"role-{s}.npz"
    m,r = [read(f.with_suffix(".json")) for f in (path,ref)]
    assert m["npz_sha256"]==sha(path) and r["npz_sha256"]==sha(ref)
    assert m["commit"]=="4131f2d75a11bf82d2eb78a2f135be6377b55e7a"
    assert m["branch"]=="research/affine-prompt-residual"
    assert m["endpoint_error"]<1e-4 and m["text"]==sha(PREVIOUS/"text.json")
    script = "experiments/affine_prompt_residual/study.py"
    tree = ast.parse((ROOT/script).read_bytes())
    p, = [ast.literal_eval(v.value) for v in tree.body if isinstance(v,ast.Assign) and
          isinstance(v.targets[0],ast.Name) and v.targets[0].id=="PLAN"]
    assert m["plan"]==p
    for k in ("coverage","split","photos","queries","device","text","classes","seed"):
        assert m[k]==r[k]
    assert m["scores"]==KEYS and m["terms"]==["shared","specific","ln_scale","l2_scale"]
    for k,h in m["sources"].items():
        assert h==(r["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(path) as a,np.load(ref) as b,np.load(PREVIOUS/"text.npz") as text:
        for k in ("class_id","photo_class","query_index","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
        perm = a["perm"]
        np.testing.assert_array_equal(np.sort(perm),np.arange(601))
        np.testing.assert_array_equal(text["end"][perm],text["end"])
        assert (perm!=np.arange(len(perm))).all()
        assert all(np.isfinite(a[k]).all() for k in a.files)
        c = a["class_id"]
        word = a["word_energy"]
        assert word.shape==(4,601,2)
        assert abs(word[:,:,0].sum()-text["power"][-1,2,0,:,0].sum())<1e-4
        print(s,"word attribution",word[:,:,0].sum(1)/word[:,:,0].sum())
        h1 = []
        for role in ("sketch","photo"):
            v,z = a[role+"_terms"],a[role+"_shift"]
            n = m["queries" if role=="sketch" else "photos"]
            assert v.shape==(n,5,2) and z.shape==(n,7,3)
            np.testing.assert_allclose(v[:,0,0],v[:,1:,0].sum(1),atol=1e-10)
            np.testing.assert_allclose(v[:,0,0],z[:,0,1],atol=1e-10)
            np.testing.assert_allclose(z[:,4,0]+z[:,5,0],z[:,0,1],atol=1e-10)
            np.testing.assert_allclose(z[:,:,2],z[:,0:1,1]+z[:,:,1]-2*z[:,:,0],atol=1e-10)
            np.testing.assert_allclose(z[:,-1,:2],0,atol=1e-10)
            values = v.mean(0)
            fraction = values[1:,0]/values[0,0]
            print(s,role,"fractions",np.round(fraction,6),"error ratio",np.round(z.mean(0)[:,2]/values[0,0],5))
            h1.append(fraction[1]>.5)
        for k,rk in (("forward","swap7"),("reverse","swap0")):
            delta = abs(a[k][:,:2].astype(float)-b[rk][:,:2])
            print(s,k,"replay",delta.mean(0),delta.max(0))
            assert delta.mean(0).max()<2e-5 and delta.max()<.010001
        np.testing.assert_array_equal(a["common_only"],a["common_reverse"])
        for k in KEYS:
            v = a[k].astype(float)
            row = m["results"][k]
            assert v.shape==(m["queries"],9)
            np.testing.assert_allclose(100*v[:,:2].mean(0),row["ap_p"])
            np.testing.assert_allclose(v[:,5].mean(),row["win"])
            assert (v[:,1]==0).sum()==row["misses"] and (v[:,7]<11).sum()==row["source"]
        diffs = {}
        for k,other in zip(KEYS[::2],KEYS[1::2],strict=True):
            d = a[k].astype(float)-a[other]
            diffs[k] = d[:,0]
            print(s,k,"AP",np.round(100*np.array([a[t][:,0].mean(dtype=float) for t in (k,other)]),5),
                  "delta",effect(d[:,0],c),"win",effect(d[:,5],c))
        total = diffs["forward"]/2
        h2 = all(diffs["specific"].mean()>v.mean() for v in (total,diffs["shared"],diffs["shuffled"]))
        h3 = all(diffs["content"].mean()>v.mean() for v in (total,diffs["scales"]))
        for key,control in (("specific","shared"),("specific","shuffled"),("content","scales")):
            print(s,key,control,"role gap contrast",effect(diffs[key]-diffs[control],c))
        print(s,"H1 H2 H3",all(h1),h2,h3)


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
