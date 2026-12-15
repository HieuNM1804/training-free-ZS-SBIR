"""How much of the point change cannot fit into the combined AP range?"""

import numpy as np

from experiments.fixed_prefix_routing.verify_query import DIR, SPLITS, effect, read, sha


def check(s):
    assert s in SPLITS[:2]
    f = DIR/f"read-{s}.npz"
    assert sha(f)==read(f.with_suffix(".json"))["npz_sha256"]
    with np.load(f) as a:
        c = a["class_id"]
        v,b,f0,f1 = (a[k][:,0].astype(float) for k in
                        ("visual_conditional","visual_static","full_conditional","full_static"))
        raw = b-v
        observed = f1-f0
        for x in (v,b,f0,f1):
            assert x.min()>=0 and x.max()<=1
        # Equal absolute change per query, clipped only to the mathematical range of AP.
        feasible = np.clip(raw,-f0,1-f0)
        a_pos,a_neg = np.maximum(raw,0),np.minimum(raw,0)
        lost = np.maximum(a_pos-(1-f0),0)
        spared = np.maximum(-a_neg-f0,0)
        np.testing.assert_allclose(raw-feasible,lost-spared,atol=1e-10)
        np.testing.assert_allclose(raw-observed,lost-spared+feasible-observed,atol=1e-10)
        # Exact control: match each effect with every other combined baseline in its class.
        def cross(values,available):
            out = np.zeros_like(values)
            for label in np.unique(c):
                pick = c==label
                x = values[pick]
                opportunity = available[pick]
                order = np.sort(opportunity)
                count = np.searchsorted(order,x)
                sums = np.concatenate(([0.],np.cumsum(order)))
                tmp = (x*count-sums[count]-np.maximum(x-opportunity,0))/(len(x)-1)
                out[pick] = tmp
            return out
        null_p = cross(a_pos,1-f0)
        null_n = cross(-a_neg,f0)
        print(s,"crossed in class",effect(null_p-null_n,c),
              "net paired minus crossed",effect(lost-spared-null_p+null_n,c))
        print(s,"actual excess by sign",effect(lost-null_p,c),effect(spared-null_n,c))
        print(s,"raw change",effect(raw,c),"observed",effect(observed,c),"range-clipped",effect(feasible,c))
        print(s,"positive lost, negative spared",effect(lost,c),effect(spared,c))
        print(s,"net cannot fit",effect(raw-feasible,c),"remaining",effect(feasible-observed,c))
        for k,z in (("raw",raw),("feasible",feasible),("observed",observed)):
            print(s,k,"gains, losses",np.round(100*np.array([z.clip(min=0).mean(),z.clip(max=0).mean()]),5))
        for group,mask in (("increase",raw>0),("decrease",raw<0),("unchanged",raw==0)):
            print(s,group,int(mask.sum()),"contributions raw feasible observed",
                  np.round([100*(t*mask).mean() for t in (raw,feasible,observed)],5),
                  "combined up/down/equal",[(mask&r).sum().item() for r in (observed>0,observed<0,observed==0)])


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
