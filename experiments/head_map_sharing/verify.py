"""Verify complete pairwise head diagnostics and allocate gains to shared and specific logits."""

import numpy as np

from experiments.initial_query_controls.verify import DIR as OLD,verify
from experiments.layernorm_fiber.verify import ROOT,SPLITS
from experiments.relation_origin.verify import effect

DIR = ROOT/"docs/results/head-map-sharing/results"
PATHS = ("native","initial")
TAGS = ("original","conditional","common","residual","other_head","swap_residual",
        "average_probability","shared_with_mass")


def audit(s):
    keys = tuple(p+"_"+k for p in PATHS for k in TAGS)
    a,m = verify(DIR/f"heads-{s}.json",s,"head-map-sharing",keys)
    q = a["class_id"]
    with np.load(OLD/f"constant-{s}.npz") as b:
        for p in ("raw_","seen_"):
            for k,l in (("native_original","native"),("initial_original","initial"),
                        ("initial_conditional","location_only")):
                diff = a[p+k][:,:2]-b[p+l][:,:2]
                assert abs(diff[:,0]).max()<.001 and abs(diff[:,1]).max()<.00501
                assert abs(diff.mean(0,dtype=float)).max()<2e-5
    for key,n in (("anchor",4096),("sketch",len(q)),("photo",m["photos"])):
        z = a[key].astype(float)
        assert z.shape==(n,2,9) and np.isfinite(z).all()
        assert (z[:,:,:2]>=0).all() and (abs(z[:,:,[2,3,5,6,7,8]])<1.00001).all()
        np.testing.assert_allclose(z[:,0,2:4],z[:,1,2:4])
        np.testing.assert_allclose(z[:,:,0],z[:,:,4]**2,rtol=1e-5)
        mean = z.mean(0)
        print(s,key,"shared logit energy",np.round(mean[:,0]/mean[:,:2].sum(1),5),"means",np.round(mean,5))
    for p in ("raw_","seen_"):
        u,v,y,z = [a[p+k][:,0].astype(float) for k in ("native_conditional","initial_swap_residual",
                                                        "native_swap_residual","initial_conditional")]
        shared,special = ((v-u)+(z-y))/2, ((y-u)+(z-v))/2
        np.testing.assert_allclose(shared+special,z-u,atol=1e-10)
        print(s,p,"contributions",effect(shared,q),effect(special,q),"total",effect(z-u,q))
        for t in ("common","other_head","average_probability","residual"):
            print(s,p,t,"minus conditional",effect(a[p+"initial_"+t][:,0]-z,q))
    return a["anchor"]


if __name__=="__main__":
    np.testing.assert_allclose(*[audit(s) for s in SPLITS[:2]],atol=1e-5)
