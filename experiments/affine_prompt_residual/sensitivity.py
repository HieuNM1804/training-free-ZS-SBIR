"""Paired AP and source sensitivity of the common-prompt intervention, for both Sketchy splits."""

import csv
import io
import sys

import numpy as np

from experiments.affine_prompt_residual.verify import DIR, SPLITS, read, sha


NAMES = ("AP","precision","miss_rate","source_win","source_hit")
PAIRS = ("canonical","canonical_b1","specific_b1","canonical_product","specific_product",
         "only_lexical","only_b1","shared","shuffle")


def load(s):
    path = DIR/f"full-{s}.npz"
    rec = read(path.with_suffix(".json"))
    assert sha(path)==rec["npz_sha256"]
    with np.load(path) as a:
        def fields(k):
            x = a[k].astype(float)
            return np.column_stack((x[:,0],x[:,1],x[:,1]==0,x[:,5],x[:,7]<11))*100
        labels = np.array(rec["classes"])[a["class_id"]]
        effects = np.stack([fields("specific")-fields(k) for k in PAIRS],1)
        return labels,effects,a["nonpilot"]


def table():
    data = [load(s) for s in SPLITS[:2]]
    union = np.unique(np.concatenate([v[0] for v in data]))
    n = len(union)
    assert n==42
    weights = np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=5000)
    w = np.vstack((np.ones(n),1-np.eye(n),weights))
    result = io.StringIO()
    writer = csv.writer(result,lineterminator="\n")
    writer.writerow(["panel","specific_vs","metric","difference","low95","high95","min_omit","max_omit"])
    for panel in ("full","without_pilot_sources"):
        estimates = []
        for names,val,held in data:
            keep = held if panel!="full" else np.ones(len(held),dtype=bool)
            j = np.searchsorted(union,names[keep])
            size = np.bincount(j,minlength=n)
            den = w@size
            assert den.min()>0
            total = np.zeros((n,len(PAIRS)*len(NAMES)))
            np.add.at(total,j,val[keep].reshape(len(j),-1))
            estimates.append(((w@total)/den[:,None]).reshape(len(w),len(PAIRS),len(NAMES)))
        y = np.mean(estimates,axis=0)
        for i,k in enumerate(PAIRS):
            for m,name in enumerate(NAMES):
                x = y[:,i,m]
                out = [x[0],*np.quantile(x[n+1:],[.025,.975]),x[1:n+1].min(),x[1:n+1].max()]
                if k=="canonical" or name=="AP":
                    print(panel,k,name,np.round(out,5))
                writer.writerow([panel,k,name,*[f"{v:.8f}" for v in out]])
    return result.getvalue()


if __name__=="__main__":
    path = DIR.parent/"sensitivity.csv"
    text = table()
    if "--write" in sys.argv:
        path.write_bytes(text.encode())
    assert path.read_bytes()==text.encode()
