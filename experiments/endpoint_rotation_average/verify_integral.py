"""Validate the direct 512D checks and 4,096 correlated word frames per source."""

import numpy as np

from experiments.endpoint_rotation_average.verify import DIR, SPLITS, metadata


def audit(split):
    m,file = metadata(split,integral=True)
    _,reference = metadata(split)
    assert m["draws"]==4096
    assert m["fields"]==["analytic","observed","predicted","sd","uniform","uniform_sd","positive","concentration"]
    assert m["checks"]==["basis","frame","gram","sum","axes","norms","new_basis","rotated_projected",
                         "actual_profiles","power","orthogonality"]
    with np.load(file) as a, np.load(reference) as b:
        idx,values,errors = a["query_index"],a["values"],a["errors"]
        src = a["source_id"]
        assert np.isfinite(values).all() and np.isfinite(errors).all() and errors.min()>=0
        assert errors.shape==(len(a["selected"]),11)
        np.testing.assert_array_equal(b["source_id"][idx],src)
        np.testing.assert_array_equal(b["class_id"][idx],a["class_id"])
        np.testing.assert_array_equal(np.unique(src),np.sort(a["selected"]))
        np.testing.assert_array_equal(np.sort(idx),np.flatnonzero(np.isin(b["source_id"],a["selected"])))
        assert (np.bincount(a["class_id"][np.unique(src,return_index=True)[1]])==2).all()
        exact, observed, matched, sd, uniform, ud, positive, peak = values.T
        np.testing.assert_allclose(exact,b["raw_word"][idx,0]-b["residual"][idx,0],atol=1e-6)
        np.testing.assert_allclose(observed,b["raw_word"][idx,0],atol=2e-4)
        assert ((positive>=0)&(positive<=1)&(peak>0)&(peak<=1+1e-6)).all()
        print(split,"sources and queries",len(a["selected"]),len(src),"mean fraction lower",positive.mean())
        print(split,"geometry errors",errors.max(0))
        assert errors[:,[1,2,4,5,6,7,10]].max()<1e-9 and errors[:,3].max()<1e-6
        assert errors[:,[0,8,9]].max()<1e-3
        for name,x,sigma in (("matched",matched,sd),("uniform",uniform,ud)):
            assert sigma.min()>0
            deviation = x-exact
            z = deviation*np.sqrt(m["draws"])/sigma
            print(split,name,"bias/MAE/max abs",deviation.mean(),abs(deviation).mean(),abs(deviation).max(),
                  "standard errors RMS/max",np.sqrt(np.mean(z*z)),abs(z).max())
            assert abs(z).max()<6
        print(split,"paired observed excess",np.mean(observed-exact))


if __name__=="__main__":
    for split in SPLITS[:2]:
        audit(split)
