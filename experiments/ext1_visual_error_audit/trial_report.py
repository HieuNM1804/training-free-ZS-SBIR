"""Aggregate the locked one-mechanism trials from Ext-1 and compare their paired AP."""
import csv
import numpy as np
from experiments.ext1_visual_error_audit.details import load, ci, cluster, DIR


TRIALS = ("coverage","detail","fields","multiplicity","cross","shift")


def report():
    z, ref = load("zero")
    old, o = load("recorded")
    assert ref["seen"] == 0 and o["seen"]==4096
    assert ref["coverage"]==o["coverage"]
    labels = z["class_id"]
    assert len(z["photo_class"])==17100 and len(labels)==14179 and len(np.unique(labels))==25
    data = {"zero": z, "recorded": old}
    for k in TRIALS:
        a, m = load("mvp-"+k)
        assert m["name"]==k and m["seen"]==0
        assert m["inputs"]==ref["tensors"] and m["reference"]==ref["sha256"]
        assert m["checkpoint"]==ref["checkpoint"] and m["coverage"]==ref["coverage"]
        data[k] = a
    for a in data.values():
        for k in ("class_id","source_id","photo_class","query_index"):
            np.testing.assert_array_equal(a[k],z[k])
        assert a["ap_p"].shape==(14179,2) and np.isfinite(a["ap_p"]).all()
    ap = np.stack([a["ap_p"][:,0] for a in data.values()],1).astype(float)*100
    p100 = np.stack([a["ap_p"][:,1] for a in data.values()],1).astype(float)*100
    means = ap.mean(0)
    draws = cluster(ap,labels)
    dif = means[:,None]-means[None,:]
    by_class = np.zeros((25,len(data)))
    np.add.at(by_class,labels,ap)
    by_class /= np.bincount(labels)[:,None]
    assert np.allclose(np.average(by_class,axis=0,weights=np.bincount(labels)),means)
    dz, dr = [ci(draws-draws[:,j:j+1]) for j in (0,1)]
    # Descriptive interval only. Never pick a per-query or per-category method.
    i,j = list(data).index("shift"),list(data).index("coverage")
    gap = draws[:,i]-draws[:,j]
    print("shift minus coverage",dif[i,j],ci(gap),"classes",sum(by_class[:,i]>by_class[:,j]))
    print("correlation of paired changes",np.corrcoef((ap[:,i]-ap[:,0]),(ap[:,j]-ap[:,0]))[0,1])
    print("conditional bootstrap fraction above raw threshold",
          dict(zip(data, (draws>=71.39).mean(0).tolist())))
    header = ["trial","mAP","P100","delta_zero","zero_lo","zero_hi","delta_recorded",
              "recorded_lo","recorded_hi","increased_classes_vs_zero","boot_prop_gain_2_recorded","gate"]
    rows = []
    for i,k in enumerate(data):
        verdict = "baseline" if i < 2 else ("pass" if means[i]>=71.39 and min(dz[i,0],dr[i,0])>0 else "reject")
        row = [means[i],p100[:,i].mean(),dif[i,0],*dz[i],dif[i,1],*dr[i]]
        rows.append([k,*[f"{x:.7f}" for x in row],int(sum(by_class[:,i]>by_class[:,0])),
                     f"{np.mean(draws[:,i]-draws[:,1] >= 2):.5f}",verdict])
    for fname, lines in (("trials.csv",[header,*rows]),("class-ap.csv",
                         [["class","count",*data],*[[name,int(sum(labels==t)),
                           *[f"{x:.7f}" for x in by_class[t]]] for t,name in enumerate(ref["classes"])]])):
        with (DIR.parent/fname).open("w",encoding="utf-8",newline="") as f:
            csv.writer(f,lineterminator="\n").writerows(lines)
    for row in rows:
        print(row[0],row[1],row[-1])


if __name__=="__main__":
    report()
