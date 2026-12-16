"""Run lightweight verification of the Ext-1 archive only. No CUDA or torch required."""
import csv
import re
import numpy as np

from experiments.ext1_visual_error_audit.details import load
from experiments.ext1_visual_error_audit.summary import DIR, ROOT, one_query


def direct():
    ref = np.array([3,1,4,5,2])
    other = np.array([3,1,2,4,5])
    rank = np.array([5,1,2,3,4])
    relevant = np.array([True,False,False,False,False])
    np.testing.assert_allclose(one_query(rank,relevant,ref,[other]),[.2,.2,.2,.2,0])
    np.testing.assert_allclose(one_query(rank,relevant,ref,[]),[0,0,0,0,.8])
    rng = np.random.default_rng(42)
    for _ in range(250):
        n = int(rng.integers(2,64))
        orders = np.array([rng.permutation(n)+1 for _ in range(rng.integers(2,11))])
        pos = rng.integers(0,2,n).astype(bool)
        pos[0] = True
        loss = one_query(orders[0],pos,orders[1],orders[2:])
        hit = np.sort(orders[0,pos])
        gap = 1-np.mean(np.arange(1,len(hit)+1)/hit)
        np.testing.assert_allclose(loss.sum(),gap,rtol=0,atol=1e-13)
        assert np.all(loss>=0)


def main():
    direct()
    archives = list(DIR.glob("*.npz"))
    assert {a.stem for a in archives}=={a.stem for a in DIR.glob("*.json")}
    for file in archives:
        raw,meta = load(file.stem)
        assert meta["split"]=="sketchy_1"
        if file.stem.startswith("mvp-"):
            assert meta["seen"]==0
        for k,d in raw.items():
            assert d.dtype.kind in "ifub" and np.isfinite(d).all(),(file.name,k)
    for doc in DIR.parent.glob("*.md"):
        body = doc.read_text("utf8")
        assert body.count("$$")%2==0 and "\ufffd" not in body
        for target in re.findall(r"\]\(([^)]+)\)",body):
            if target.startswith("https://"):
                continue
            path = (doc.parent / target.split("#")[0]).resolve()
            assert path.is_relative_to(ROOT) and path.exists(), (doc.name, target)
    for name,n in (("zero-pairs",600),("recorded-pairs",600),("class-ap",25),
                   ("source-by-class",125),("trials",8),("full-source",9),("comparison-b1",7)):
        with (DIR.parent/(name+".csv")).open("r", encoding="utf8", newline="") as f:
            assert len(list(csv.DictReader(f)))==n
    print("Verified Ext-1 archives",len(archives),"and 252 AP checks, local links and CSV row counts.")


if __name__=="__main__":
    main()
