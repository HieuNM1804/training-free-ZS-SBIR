"""Check raw, B1, word and paired score changes against the full-gallery comparisons."""

import numpy as np

from experiments.cls_redistribution_control.verify import DIR as OLD,ROOT,SPLITS,sha,read,effect,summary
from experiments.reference_free_read.verify import DIR as CLEAN

DIR = ROOT/"docs/results/redistribution-text-transfer/results"


def check(s):
    f = DIR/f"text-{s}.json"
    m,prior = read(f),read(OLD/f"ar-{s}.json")
    assert m["branch"]=="research/redistribution-text-transfer" and m["commit"]=="1aed60343dda5e8bebea6bb7e085c9b9979b7827"
    assert m["device"]=="Tesla T4" and m["seed"]==42 and m["npz_sha256"]==sha(f.with_suffix(".npz"))
    assert m["replay"]<1e-4 and m["anchors"]==0 and (m["k"],m["beta"])==(601,30)
    assert m["reads"]==["native","ar","static"]
    for k in ("classes","coverage","queries","photos","split","columns"):
        assert m[k]==prior[k]
    for k,h in m["sources"].items():
        assert h==(prior["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(f.with_suffix(".npz")) as a,np.load(OLD/f"ar-{s}.npz") as b,np.load(
            CLEAN/f"clean-{s}.npz") as c:
        ids,q = a["query_index"],a["class_id"]
        assert len(q)==m["pilot"] and (np.bincount(q)==32).all()
        for k in ("query_index","source_id","class_id"):
            np.testing.assert_array_equal(a[k],b[k][ids])
            np.testing.assert_array_equal(a[k],c[k][ids])
        for k,ref in [("visual_00",b["cls_original"]),("visual_11",b["cls_redistributed"]),
                      ("visual_22",b["cls_static"]),("text_00",c["b1"]),("word_00",c["overlap"]),
                      ("joint_00",c["b1_overlap"])]:
            d = abs(a[k][:,:2]-ref[ids,:2])
            print(s,"replay",k,d.mean(0,dtype=float),d.max(0))
            assert d.mean(0,dtype=float).max()<5e-5 and d[:,0].max()<.01 and d[:,1].max()<.010001
        for role,n in (("sketch",len(q)),("photo",m["photos"])):
            z = a[role].astype(float)
            assert z.shape==(n,3,5) and np.isfinite(z).all()
            assert (z>=0).all() and (z[:,:,0]<=np.log(601)+1e-5).all()
            assert (z[:,:,[1,2,4]]<=1.00001).all()
            assert (z[:,0,1]==0).all() and (z[:,0,2]==1).all()
            print(s,role,"means",np.round(z.mean(0),5))
        for k,r in m["results"].items():
            assert len(a[k])==len(q)
            summary(a[k],r)
        for key in ("visual","text","word","joint"):
            base = a[key+"_00"][:,0].astype(float)
            for j in ("1","2"):
                first,second,end = [a[key+"_"+k][:,0].astype(float) for k in (j+"0","0"+j,j+j)]
                left,right = ((first-base)+(end-second))/2,((second-base)+(end-first))/2
                np.testing.assert_allclose(left+right,end-base,atol=1e-12)
                print(s,key,j,"AP",np.round(100*np.array([base,first,second,end]).mean(1),4),
                      "sketch",effect(left,q),"photo",effect(right,q))
                if key=="joint":
                    t,w = (a[k+"_"+j+j][:,0].astype(float) for k in ("native_words","native_text"))
                    print("joint",j,"text",effect(((t-base)+(end-w))/2,q),
                          "words",effect(((w-base)+(end-t))/2,q))
            print(s,key,"fixed minus redistributed",effect(a[key+"_22"][:,0]-a[key+"_11"][:,0],q))


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
