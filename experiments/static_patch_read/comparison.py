"""Compare the single frozen pixel API to strict B1 on exactly the same gallery rows."""

import argparse
import csv
import io

import numpy as np

from experiments.static_patch_read.verify import PREV, DIR, CANONICAL, SPLITS, read, sha, effect


def report():
    table = io.StringIO()
    writer = csv.writer(table,lineterminator="\n")
    fields = ["split","method","queries","photos","mAP","precision","misses","gain_mAP","lower_95",
              "upper_95","classes_improved","rescued_by_static","lost_by_static"]
    writer.writerow(fields)
    means = []
    for s in SPLITS:
        query = DIR/f"replay-{s}.npz"
        direct = CANONICAL/f"strict-{s}.npz"
        prior = CANONICAL/f"comparison-{s}.npz"
        previous = PREV/f"replay-{s}.npz"
        files = [query,direct,prior,previous]
        m = [read(f.with_suffix(".json")) for f in files]
        assert all(r["coverage"]==m[0]["coverage"] and r["npz_sha256"]==sha(f) for f,r in zip(files,m,strict=True))
        assert m[2]["k"]==[8,601] and m[2]["beta"]==30 and not m[2]["anchors_used_by_baselines"]
        with np.load(query) as x,np.load(direct) as b,np.load(prior) as a,np.load(previous) as z:
            for k in ("class_id","query_index"):
                np.testing.assert_array_equal(x[k],b[k])
                np.testing.assert_array_equal(x[k],a[k])
                np.testing.assert_array_equal(x[k],z[k])
            np.testing.assert_array_equal(x["query_index"],np.arange(m[0]["queries"]))
            target = x["combined_static"][:,:2].astype(float)
            success = target[:,1]>0
            q = x["class_id"]
            metrics = {"B1-8":b["B1-8"], "B1-601":b["B1-601"],"word":a["raw-word"],
                       "B1-601-times-word":a["raw-word-times-B1"],
                       "local":x["combined_original"][:,:2], "withheld":z["combined_withheld"][:,:2],"static":target}
            all_ap = []
            for k,v in metrics.items():
                assert v.shape==target.shape and np.isfinite(v).all()
                before = v[:,1]>0
                stats = effect(target[:,0]-v[:,0],q)
                ap,p = 100*v.mean(0,dtype=float)
                all_ap.append(ap)
                writer.writerow([s,k,len(q),m[0]["photos"],f"{ap:.7f}",f"{p:.7f}",int((~before).sum()),
                                 *stats[:3],int(stats[3]),int((success & ~before).sum()),int((~success & before).sum())])
            means.append(all_ap)
    y = np.mean(means,axis=0)
    print("descriptive means",y,"gains",y[-1]-y)
    return table.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    path = DIR.parent/"comparison.csv"
    data = report()
    if p.parse_args().write:
        path.write_bytes(data.encode("utf-8"))
    assert path.read_text(encoding="utf-8")==data
    print(data.strip())
