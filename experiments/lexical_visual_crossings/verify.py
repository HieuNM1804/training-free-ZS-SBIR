"""Check five exact pair margins and attribute all shifts of a pairwise accuracy measure."""

import re

import numpy as np

from experiments.conditional_patch_response.verify import DIR as PREV
from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, read, sha
from experiments.relation_origin.verify import effect

DIR = ROOT/"docs/results/lexical-visual-crossings/results"


def events(hist,q):
    # All categories have mutually exclusive codes. Include ties with half credit.
    a,b,c,d,w = np.indices((3,)*5).reshape(5,243)
    den = hist.sum(1)
    h = hist.astype(float)/den[:,None]
    np.testing.assert_allclose(h.sum(1),1.)
    old = h @ ((b-a)/2)
    new = h @ ((d-c)/2)
    print("total pairs",int(den.sum()),"geometric gain",effect(old,q),"after words",effect(new,q))
    change = (d-c)/2 - (b-a)/2
    clean = (a!=1)&(b!=1)&(c!=1)&(d!=1)
    stable = (a==b)
    parts = []
    for label,mask in (("already corrected",(c==2)&(d==2)&clean),
                       ("both wrong",(c==0)&(d==0)&clean),
                       ("new crossings",stable & (c!=d)&clean),
                       ("reversal",(a!=b)&(c!=d)&(a!=c)&clean),
                       ("ties",~clean)):
        x = h @ (change*mask)
        parts.append(x)
        print(label, effect(x,q))
    np.testing.assert_allclose(np.sum(parts,0),new-old,atol=1e-11)
    print("gain change",effect(new-old,q))
    for tag,idx in (("fix",(a==0)&(b==2)),("loss",(a==2)&(b==0))):
        f = h.mean(0)*idx
        report = [f.sum(),*(100*f[sel].sum()/f.sum() for sel in (
            (c==2)&(d==2),(c==0)&(d==0),(a==c)&(b==d),(a==d)&(b==c),(c==1)|(d==1),(w==2)))]
        np.testing.assert_allclose(sum(report[1:6]),100.)
        print(tag,"mass, both right, both wrong, survives, reversed, tie, lexical right",np.round(report,5))
    print("word only correct",effect(h@(w/2),q))


def verify(s):
    path = DIR/f"crossings-{s}.json"
    m = read(path)
    prev = read(PREV/f"pilot-{s}.json")
    assert m["device"]=="Tesla T4" and m["branch"]=="research/lexical-visual-crossings"
    assert m["label_diagnostic"] and m["seed"]==42 and m["anchors"]==4096
    assert re.fullmatch("[0-9a-f]{40}",m["commit"])
    assert m["npz_sha256"]==sha(path.with_suffix(".npz"))
    assert m["columns"]==["before","after","before_word","after_word","word"]
    assert m["order"]==["loss","tie","win"] and m["k"]==(200 if s=="sketchy_2" else 100)
    assert (m["queries"],m["photos"])==PROTOCOL[s]
    assert max(m[k] for k in ("b1_error","replay","original_error","error"))<1e-4
    for k,v in m["sources"].items():
        assert v==(prev["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    for k in ("coverage","bank","classes","pilot","split"):
        assert m[k]==prev[k]
    with np.load(path.with_suffix(".npz")) as a, np.load(PREV/f"pilot-{s}.npz") as b:
        for k in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[k],b[k])
        q, counts = a["class_id"],a["photos_by_class"]
        assert counts.sum()==m["photos"] and counts.min()>m["k"]
        for mode in ("visual","geometry"):
            total = a[mode+"_all"]
            tail = a[mode+"_tail"]
            np.testing.assert_array_equal(total.sum(1),counts[q]*(counts.sum()-counts[q]))
            np.testing.assert_array_equal(tail.sum(1),counts[q]*m["k"])
            assert (total>=tail).all() and (tail>=0).all()
            x = total.reshape(len(q),3,3,3,3,3)
            for j in range(5):
                check = np.moveaxis(x,j+1,1).reshape(len(q),3,-1).sum(2)
                np.testing.assert_array_equal(check[:,[2,1]],a[mode+"_exact"][:,j])
            for key,h in (("all",total),("tail",tail)):
                print(s,mode,key)
                events(h,q)
        np.testing.assert_array_equal(a["visual_exact"][:,4],a["geometry_exact"][:,4])


if __name__=="__main__":
    for s in SPLITS[:2]:
        verify(s)
