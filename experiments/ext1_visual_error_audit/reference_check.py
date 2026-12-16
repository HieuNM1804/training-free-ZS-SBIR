"""Frozen historical and corrected references on Ext-1, for reporting only."""
import csv
import numpy as np
from experiments.ext1_visual_error_audit.details import ROOT, DIR, load, cluster, ci, sha
from experiments.ext1_visual_error_audit.trial_report import TRIALS


def main():
    d = ROOT/"docs/results/fixed-prefix-routing/results"
    cmp,c = load(d/"compare-sketchy_1.npz","npz_sha256")
    exp,e = load(d/"explicit-sketchy_1.npz","npz_sha256")
    old,o = load(ROOT/"docs/results/reference-free-read/results/clean-sketchy_1.npz","npz_sha256")
    z,m = load("zero")
    assert c["text"] == e["text"] and o["anchors"] == 0
    for ref, metadata in ((old,o),(cmp,c),(exp,e)):
        for key in ("class_id","query_index","source_id"):
            np.testing.assert_array_equal(ref[key],z[key])
        for role in ("sketch","photo"):
            assert metadata["coverage"][role]["path_sha256"]==m["coverage"][role]
    for key,b in (("bank_b1",old), ("explicit_b1",cmp)):
        x,y = exp[key].astype(float), b["b1"][:,:2].astype(float)
        print(key,x.shape,100*x.mean(0),"max replay gap",np.abs(x-y).max())
        np.testing.assert_array_equal(x[:,1],y[:,1])
        np.testing.assert_allclose(x.mean(0),y.mean(0),rtol=0,atol=1e-7)
        err = np.abs(x-y)
        print("mean absolute gap",err.mean(0),"rows with AP error above 2e-5",int((err[:,0]>2e-5).sum()))
        if key=="explicit_b1":
            np.testing.assert_allclose(err.max(0),c["results"]["b1"]["max_error"],rtol=1e-8)
            np.testing.assert_allclose(err.mean(0),c["results"]["b1"]["mean_error"],rtol=1e-8)
            assert c["reference"]==sha(d/"explicit-sketchy_1.json")
        else:
            np.testing.assert_allclose(y.mean(0)*100,o["results"]["b1"]["ap_p"])
    strong = exp["explicit_b1"][:,0].astype(float)*100
    classes = z["class_id"]
    rows = []
    for tag in ("zero",*TRIALS):
        a = z if tag=="zero" else load("mvp-"+tag)[0]
        for col in ("class_id","query_index","source_id","photo_class"):
            np.testing.assert_array_equal(a[col],z[col])
        diff = a["ap_p"][:,0].astype(float)*100-strong
        boot = cluster(diff[:,None],classes)[:,0]
        vals = [strong.mean(),diff.mean(),*ci(boot),np.mean(boot>=4)]
        rows.append([tag,*[f"{x:.7f}" for x in vals]])
        print(tag,np.round(vals,4))
    with (DIR.parent/"comparison-b1.csv").open("w",newline="",encoding="utf8") as dest:
        w = csv.writer(dest,lineterminator="\n")
        w.writerow(["visual_trial","corrected_B1","mean_delta","delta_lo","delta_hi","boot_prop_gain_4"])
        w.writerows(rows)


if __name__=="__main__":
    main()
