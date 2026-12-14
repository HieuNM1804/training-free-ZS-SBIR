"""Check the two query-specific covariance baselines against the complete earlier rankings."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import PROTOCOL,SPLITS,ROOT,read,sha
from experiments.relation_origin.verify import effect

DIR=ROOT/"docs/results/conditional-contrast-geometry/results"
OLD=ROOT/"docs/results/patch-contrast-subspace/results"


def audit(s):
    path=DIR/f"projection-{s}.json"
    m=read(path)
    old=read(OLD/f"axis-{s}.json")
    assert (m["queries"],m["photos"])==PROTOCOL[s] and m["seed"]==42 and m["label_diagnostic"]
    assert m["branch"]=="research/conditional-contrast-geometry" and m["device"]=="Tesla T4"
    assert re.fullmatch("[0-9a-f]{40}",m["commit"]) and m["replay"]<1e-4 and np.max(m["encoder"])<1e-4
    for k,v in m["sources"].items():
        assert v==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    assert m["npz_sha256"]==sha(path.with_suffix(".npz"))
    for k in ("classes","coverage","columns"):
        assert old[k]==m[k]
    with np.load(path.with_suffix(".npz")) as a,np.load(OLD/f"axis-{s}.npz") as b:
        q=a["class_id"]
        for k in ("class_id","source_id","query_index"):
            np.testing.assert_array_equal(a[k],b[k])
        x=a[m["primary"]]
        for tag in ("contrast","misregistered","pc1"):
            alpha,trace,rest=a[tag+"_moments"].T
            assert (alpha>=0).all() and (alpha<=1+1e-6).all() and (trace>0).all()
            np.testing.assert_allclose(alpha**2+rest**2,1.,atol=2e-6)
            np.testing.assert_array_equal(a[tag+"_direct"][:,4:6]<11,b[tag][:,4:6]<11)
            for case,scale in (("permutation",1./trace),("projection",alpha)):
                base=a[tag+"_direct"][:,:3]
                expected=a["covariance"][:,:3]*scale[:,None]
                np.testing.assert_allclose(a[tag+"_"+case][:,:3],base-expected,atol=2e-6)
            print(s,tag,"mean alignment and unexplained",np.mean(alpha),np.mean(rest))
        flags=[]
        for name,r in m["results"].items():
            v=a[name]
            c=a[name+"_bias"]
            assert v.shape==(m["queries"],len(m["columns"])) and np.isfinite(v).all()
            assert len(c)==m["photos"] and abs(c.mean())<1e-7
            np.testing.assert_allclose(v.mean(0),r["means"],atol=1e-8)
            np.testing.assert_allclose((c*c).mean()/v[:,8].mean(),r["share"],atol=1e-8)
            assert (v[:,4]<11).sum()==r["within"] and (v[:,5]<11).sum()==r["full"]
            print(s,name,r["full"],r["within"],round(100*r["share"],3),round(100*r["means"][6],3),
                  "top1",effect(x[:,6]-v[:,6],q),"hits",effect((x[:,5]<11).astype(float)-(v[:,5]<11),q))
            if name in ("contrast_direct","misregistered_projection"):
                flags.append((x[:,5]<11).sum()>r["full"] and x[:,6].mean()>r["means"][6])
        assert len(flags)==2
        return all(flags)


if __name__=="__main__":
    outcomes=[audit(s) for s in SPLITS[:2]]
    print("Advance",all(outcomes))
