"""Verify pre-LN correction against all-row matched controls and source-held-out subsets."""

import ast
import numpy as np

from experiments.affine_prompt_residual.verify import DIR, PREVIOUS, ROOT, SPLITS, effect, read, sha
from experiments.affine_prompt_residual.verify_pilot import KEYS as PILOT


KEYS = list(PILOT)+[k+"_"+t for k in ("canonical","specific") for t in ("b1","raw","product")]
COMMIT = "4e6312c2756468aa073a98dcce6ad2a86bf272ec"


def check(s):
    f = DIR/f"full-{s}.npz"
    p = DIR/f"pilot-{s}.npz"
    orig = PREVIOUS/f"explicit-{s}.npz"
    controls = PREVIOUS/f"compare-{s}.npz"
    shift = DIR/f"shift-{s}.npz"
    m = read(f.with_suffix(".json"))
    for path in (f,p,orig,controls,shift):
        v = read(path.with_suffix(".json"))
        assert sha(path)==v["npz_sha256"]
        for k in ("text","coverage","split","queries","photos","device","seed","classes"):
            assert v[k]==m[k]
    assert m["commit"]==COMMIT and m["keys"]==KEYS
    assert m["inputs"]=={t:sha(DIR/f"pilot-{t}.json") for t in SPLITS[:2]}
    script = "experiments/affine_prompt_residual/full.py"
    tree = ast.parse((ROOT/script).read_bytes())
    design, = [ast.literal_eval(v.value) for v in tree.body if isinstance(v,ast.Assign)
               and isinstance(v.targets[0],ast.Name) and v.targets[0].id=="PLAN"]
    assert design==m["plan"]
    meta = read(p.with_suffix(".json"))
    assert m["sources"]=={**meta["sources"],script:sha(ROOT/script)}
    assert m["bank"]==meta["bank"] and m["branch"]==meta["branch"] and m["endpoint_error"]<1e-4
    with np.load(f) as a,np.load(p) as panel,np.load(orig) as old,np.load(controls) as ref,np.load(shift) as law:
        idx,c = panel["query_index"],a["class_id"]
        for k in ("class_id","query_index","source_id"):
            for other in (old,ref,law):
                np.testing.assert_array_equal(a[k],other[k])
            np.testing.assert_array_equal(a[k][idx],panel[k])
        held = a["nonpilot"]
        np.testing.assert_array_equal(held,~np.isin(a["source_id"],panel["source_id"]))
        assert not held[idx].any() and np.bincount(c[held]).min()>0
        print(s,"held",held.sum(),"sources",len(np.unique(a["source_id"][held])))
        scores = {}
        for k in KEYS:
            x = scores[k] = a[k].astype(float)
            r = m["results"][k]
            assert x.shape==(len(c),9) and np.isfinite(x).all()
            np.testing.assert_allclose(100*x[:,:2].mean(0),r["ap_p"])
            np.testing.assert_allclose(100*x[held,0].mean(),r["nonpilot"])
            np.testing.assert_allclose(x[:,5].mean(),r["win"])
            assert (x[:,1]==0).sum()==r["misses"] and (x[:,7]<11).sum()==r["source"]
            if k in PILOT:
                diff = abs(x[idx,:2]-panel[k][:,:2])
                np.testing.assert_allclose(diff.mean(0),r["replay_mean"],atol=1e-9)
                np.testing.assert_allclose(diff.max(0),r["replay_max"],atol=1e-7)
                assert diff.mean(0).max()<2e-5 and diff.max()<.010001
            print(s,k,np.round([*r["ap_p"],100*r["win"],r["nonpilot"]],6),r["source"],r["misses"])
        for k,x in (("canonical",old["explicit_conditional"]),("canonical_raw",ref["raw"]),
                    ("canonical_product",ref["product"]),("canonical_b1",ref["b1"]),("specific_raw",law["specific"])):
            err = abs(scores[k][:,:2]-x[:,:2])
            print(s,k,"replay",err.mean(0),err.max(0))
            assert err.mean(0).max()<2e-5 and err.max()<.010001
        for k in KEYS:
            if k=="specific":
                continue
            d = scores["specific"]-scores[k]
            print(s,"vs",k,"AP",effect(d[:,0],c),"held",effect(d[held,0],c[held]),"win",effect(d[:,5],c))
        for tag in ("b1","raw","product"):
            d = scores["specific_"+tag]-scores["canonical_"+tag]
            print(s,tag,"change",effect(d[:,0],c))
            dd = scores["specific"]-scores["canonical"]-d
            print(s,tag,"incremental change",effect(dd[:,0],c))
        base,b1,w,new = [scores[k][:,0] for k in ("canonical","only_b1","only_lexical","specific")]
        print(s,"B1 route",effect(.5*(b1-base+new-w),c),"lexical",effect(.5*(w-base+new-b1),c),
              "interaction",effect(new-b1-w+base,c))
        return m["results"]


def decide(rows):
    def ap(k):
        return np.mean([r[k]["ap_p"][0] for r in rows])
    def diff(k):
        return np.mean([r["specific"][k]-r["canonical"][k] for r in rows])
    conditions = dict(each=all(r["specific"]["ap_p"][0]>75 for r in rows),
                      win=diff("win")>=0,misses=diff("misses")<=0,held=diff("nonpilot")>=0)
    for k in ("canonical","shared","shuffle"):
        conditions[k] = ap("specific")>ap(k)
    for k in ("canonical_b1","specific_b1"):
        conditions[k] = ap("specific")-ap(k)>=4
    print("average",ap("specific"),"increment",ap("specific")-ap("canonical"),"held",diff("nonpilot"),
          "miss",2*diff("misses"),"win",100*diff("win"))
    print("transfer",conditions,all(conditions.values()))


if __name__=="__main__":
    decide([check(s) for s in SPLITS[:2]])
