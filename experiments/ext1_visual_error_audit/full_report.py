"""Check full-gallery source ranks and the exact retained official category AP for two reads."""
import csv
import numpy as np

from experiments.ext1_visual_error_audit.details import load, cluster, ci, DIR


def credit(ahead,tied,k):
    return np.clip((k-ahead)/tied,0,1)


def report():
    full, meta = load("full-source")
    previous, _ = load("source-discrimination")
    assert meta["seen"] == 0
    c,src = full["class_id"],full["source_id"]
    assert np.array_equal(c,full["photo_class"][src])
    n = len(full["photo_class"])
    assert n==17100 and len(c)==14179
    results = []
    for tag in ("zero","fields"):
        trial, spec = load("zero" if tag=="zero" else "mvp-fields")
        assert spec["seen"]==0
        for col in ("class_id","source_id","photo_class"):
            np.testing.assert_array_equal(trial[col],full[col])
        r = full[tag].astype(float)
        assert r.shape==(len(c),7) and np.isfinite(r).all()
        a,t,sa,st,s,ap,p = r.T
        assert np.all(r[:,:4]==np.round(r[:,:4]))
        assert np.all((a>=sa)&(t>=st)&(st>=1)&(sa>=0)&(a+t<=n))
        np.testing.assert_allclose(trial["ap_p"],r[:,5:],rtol=0,atol=1e-6)
        np.testing.assert_allclose(previous[tag][:,0],s,rtol=0,atol=1e-5)
        cond = credit(sa,st,10)
        np.testing.assert_allclose(previous[tag][:,5],cond,rtol=0,atol=1e-7)
        within = sa+(st-1)/2
        total = a+(t-1)/2
        top1,top10,top100 = [credit(a,t,k) for k in (1,10,100)]
        assert (top10<=cond).all() and (top1<=top10).all() and (top10<=top100).all()
        results.append(np.column_stack((ap*100,p*100,top1*100,top10*100,top100*100,
                                        cond*100,within,total-within,total)))
        print(tag, "number of tied sources",sum(t>1),"@1/10/100 credits",
              np.round([top1.sum(),top10.sum(),top100.sum()],4),
              "median full rank",np.median(1+total))
    z,f = results
    delta = f-z
    labels = ("mAP","P100","source1","source10","source100","source10_same",
              "same_ahead","different_ahead","all_ahead")
    by_cls = np.zeros((25,len(labels)))
    np.add.at(by_cls,c,delta)
    rows = []
    intervals = ci(cluster(delta,c))
    for j, title in enumerate(labels):
        nums = [z[:,j].mean(),f[:,j].mean(),delta[:,j].mean(),*intervals[j]]
        count = int((by_cls[:,j]>0).sum())
        print(title,np.round(nums,5),count)
        rows.append([title,*[f"{x:.8f}" for x in nums],count])
    with (DIR.parent/"full-source.csv").open("w",newline="",encoding="utf8") as dest:
        w = csv.writer(dest,lineterminator="\n")
        w.writerow(["measurement","zero","layout","difference","low","high","classes_with_increase"])
        w.writerows(rows)
    for j in (2,3,4,5):
        print("AP down & source up",labels[j], "queries",sum((delta[:,0]<0)&(delta[:,j]>0)),
              "classes",sum((by_cls[:,0]<0)&(by_cls[:,j]>0)))
    return z,f,delta


if __name__=="__main__":
    report()
