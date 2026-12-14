"""Audit the position-only null and allocate gains over all orders of prior, residual, and within-ring."""

import numpy as np

from experiments.static_spatial_bias.verify import DIR as OLD,verify,metrics,ROOT,SPLITS,effect
from experiments.last_query_geometry.verify import increments

DIR = ROOT/"docs/results/spatial-prior-test/results"
KEYS = ("native","static","radial","within","radial_prior","radial_residual","spatial_prior",
        "spatial_residual","radial_prior_within","radial_residual_within")
CUBE = ("native","within","radial_residual","radial_residual_within",
        "radial_prior","radial_prior_within","radial","static")


def check(s):
    a,m = verify(DIR/f"prior-{s}.json",s,KEYS,"spatial-prior-test")
    q = a["class_id"]
    z,center = a["moments"].astype(float),a["center"].astype(float)
    assert z.shape==(4096+len(q)+m["photos"],8) and np.isfinite(z).all()
    assert center.shape==(2,12,49) and np.isfinite(center).all()
    np.testing.assert_allclose(center.mean(-1),0,atol=5e-7)
    xy = np.arange(7)-3
    grid = (xy[:,None]**2+xy[None]**2).flatten()
    for r in np.unique(grid):
        assert np.max(np.ptp(center[0,:,grid==r],axis=0))<1e-6
    assert (z[:,:6]>=0).all() and (z[:,:2]<=np.sqrt(18)).all() and (abs(z[:,6:])<=1.00001).all()
    means = z[:4096].mean(0)
    np.testing.assert_allclose(means[[2,4]]-means[[3,5]],(center**2).mean((1,2)),atol=1e-6)
    for name,x in zip(("anchors","sketch","photo"),np.split(z,[4096,4096+len(q)])):
        print(s,name,np.round(x.mean(0),6),"moves toward center",(x[:,0]>x[:,1]).mean())
    with np.load(OLD/f"position-{s}.npz") as b:
        for k in KEYS[:4]:
            for prefix in ("visual_","combined_"):
                d = abs(a[prefix+k][:,:2]-b[prefix+k][:,:2])
                assert d[:,0].max()<.001 and d[:,1].max()<.00501 and d.mean(0,dtype=float).max()<1e-5
    for k in ("visual","combined","gap","source","win"):
        values = {ix:metrics(a,label)[k] for ix,label in zip(np.ndindex(2,2,2),CUBE)}
        parts = increments(values)
        scale = 100 if k in ("visual","combined","win") else 1
        for i,label in enumerate(("prior","residual","within")):
            print(s,k,label,effect(parts[:,i],q,scale))
        print(s,k,"static minus spatial_prior",effect(values[1,1,1]-metrics(a,"spatial_prior")[k],q,scale))
    return center


if __name__=="__main__":
    np.testing.assert_allclose(*[check(s) for s in SPLITS[:2]],atol=1e-6)
