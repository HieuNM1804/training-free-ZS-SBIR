"""Verify the pre-LN shift ablation against full prescribed-prompt scores."""

import ast
import numpy as np

from experiments.affine_prompt_residual.verify import DIR, PREVIOUS, ROOT, SPLITS, effect, read, sha


KEYS = ("canonical","specific","shared","shuffle","only_b1","only_lexical")


def check(s):
    p = DIR/f"pilot-{s}.npz"
    full = PREVIOUS/f"explicit-{s}.npz"
    selector = ROOT/f"docs/results/conditional-noun-concentration/results/change-{s}.npz"
    m = read(p.with_suffix(".json"))
    b = read(full.with_suffix(".json"))
    for f in (p,full,selector):
        assert sha(f)==read(f.with_suffix(".json"))["npz_sha256"]
    assert m["commit"]=="9c40788c81279e60a81fb632fc7d52f2b003a4d2"
    assert m["branch"]=="research/affine-prompt-residual" and m["endpoint_error"]<1e-4
    for k in ("text","coverage","device","classes","bank","seed","photos","queries","anchors","split"):
        assert m[k]==b[k]
    script = "experiments/affine_prompt_residual/pilot.py"
    assert script in m["sources"]
    for k,h in m["sources"].items():
        assert h==(b["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    tree = ast.parse((ROOT/script).read_bytes())
    plan, = [ast.literal_eval(v.value) for v in tree.body if isinstance(v,ast.Assign)
             and isinstance(v.targets[0],ast.Name) and v.targets[0].id=="PLAN"]
    assert plan==m["plan"] and list(KEYS)==m["keys"]
    with np.load(p) as a,np.load(full) as z,np.load(selector) as panel:
        ids,c = a["query_index"],a["class_id"]
        for k in ("source_id","query_index","class_id"):
            np.testing.assert_array_equal(a[k],z[k][ids])
            np.testing.assert_array_equal(a[k],panel[k])
        assert (np.bincount(c)==32).all()
        delta = abs(a["canonical"][:,:2].astype(float)-z["explicit_conditional"][ids,:2])
        print(s,"replay error",delta.mean(0),delta.max(0))
        assert delta.mean(0).max()<2e-5 and delta.max()<.010001
        v = {k:a[k].astype(float) for k in KEYS}
        for k,x in v.items():
            assert x.shape==(len(ids),9) and np.isfinite(x).all()
            r = m["results"][k]
            np.testing.assert_allclose(x[:,:2].mean(0)*100,r["ap_p"])
            np.testing.assert_allclose(x[:,5].mean(),r["win"])
            assert (x[:,1]==0).sum()==r["misses"] and (x[:,7]<11).sum()==r["source"]
            print(s,k,np.round([*r["ap_p"],100*r["win"]],5),r["source"],r["misses"])
            if k!="specific":
                d = v["specific"]-x
                print(s,"vs",k,effect(d[:,0],c),effect(d[:,5],c))
        w,x,y,z = (v[k][:,0] for k in ("canonical","only_b1","only_lexical","specific"))
        print(s,"mean order B1",effect(.5*(x-w+z-y),c),"lexical",effect(.5*(y-w+z-x),c),
              "interaction",effect(z-x-y+w,c))
        return m["results"]


def decide(rows):
    def ap(k):
        return np.mean([r[k]["ap_p"][0] for r in rows])
    def delta(k):
        return sum(r["specific"][k]-r["canonical"][k] for r in rows)
    conditions = dict(both=all(r["specific"]["ap_p"][0]>75 for r in rows),win=delta("win")>=0,
                      misses=delta("misses")<=0)
    for k in ("canonical","shared","shuffle"):
        conditions[k] = ap("specific")>ap(k)
    print("pilot",ap("specific")-ap("canonical"),"miss",delta("misses"),"win",50*delta("win"))
    print("advance",conditions,all(conditions.values()))


if __name__=="__main__":
    decide([check(s) for s in SPLITS[:2]])
