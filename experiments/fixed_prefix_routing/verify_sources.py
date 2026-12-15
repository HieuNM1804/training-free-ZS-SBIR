"""What changes at the individual-source level when only corroboration is added?"""

import numpy as np

from experiments.fixed_prefix_routing.verify import DIR, read, sha
from experiments.fixed_prefix_routing.verify_replay import SPLITS, effect


def check(s):
    p = DIR/f"explicit-{s}.npz"
    m = read(p.with_suffix(".json"))
    assert sha(p)==m["npz_sha256"]
    with np.load(p) as a:
        source,c = a["source_id"],a["class_id"]
        x,y = a["explicit_conditional"].astype(float),a["explicit_filters"].astype(float)
        t,v = x[:,7]<11,y[:,7]<11
        print(s,"top10",v.sum(),t.sum(),"new lost",sum(t&~v),sum(~t&v))
        print(s,"W and hits",effect(x[:,5]-y[:,5],c),effect(t.astype(float)-v,c))
        ids,j,n = np.unique(source,return_inverse=True,return_counts=True)
        _,first = np.unique(source,return_index=True)
        np.testing.assert_array_equal(c[first][j],c)
        assert len(ids)==100*len(m["classes"])
        for name,z in (("win",x[:,5]-y[:,5]),("hit",t.astype(float)-v),("AP",x[:,0]-y[:,0])):
            mean = np.bincount(j,weights=z)/n
            print(s,name,"equal source",effect(mean,c[first]))
        hits = np.stack([np.bincount(j,weights=h)>0 for h in (t,v)])
        print(s,"distinct sources seen in top10",hits.sum(1),"difference",effect(hits[0]*1.-hits[1],c[first]))


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
