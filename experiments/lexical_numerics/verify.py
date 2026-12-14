"""Check the numerical control on the official order, without scoring any new method on TU."""

import numpy as np

from experiments.static_patch_read.verify import ROOT,DIR as OLD,SPLITS,read,sha

DIR = ROOT/"docs/results/lexical-numerics/results"


def verify(s):
    f = DIR/f"numeric-{s}.json"
    m,prior = read(f),read(OLD/f"replay-{s}.json")
    assert m["device"]=="Tesla T4" and m["seed"]==42 and m["branch"]=="research/lexical-numerics"
    assert m["commit"]=="8dd51dc8f5e2bc3a7e0ecc488d01e9db1b61fc0e" and m["npz_sha256"]==sha(f.with_suffix(".npz"))
    for k in ("classes","queries","photos","coverage","split"):
        assert m[k]==prior[k]
    for k,h in m["sources"].items():
        assert h==(prior["sources"][k] if k=="checkpoint" else sha(ROOT/k)),k
    with np.load(f.with_suffix(".npz")) as a,np.load(OLD/f"replay-{s}.npz") as b:
        for k in ("class_id","query_index"):
            np.testing.assert_array_equal(a[k],b[k])
        z = a["stats"]
        assert z.shape==(m["queries"],4,7) and np.isfinite(z).all()
        np.testing.assert_allclose(z.min(0),m["minimum"])
        np.testing.assert_allclose(z.max(0),m["maximum"])
        assert (z[:,:,:3]>=0).all() and z[:,:,:3].max()<1e-6
        assert (z[:,:,3]==601).all() and (z[:,:,4]==0).all()
        print(s,"full condition errors",z[:,3,:3].max(0),"cosine min",z[:,3,5].min(),
              "max logit shift range",z[:,3,6].max(),"all conditions",z[:,:,:3].max())
        return len(z)


if __name__=="__main__":
    assert sum(verify(s) for s in SPLITS)==29003
