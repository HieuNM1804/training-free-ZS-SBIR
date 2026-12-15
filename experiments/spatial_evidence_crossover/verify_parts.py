"""Projection ablations on the original full galleries, compared with early patch structure."""

import numpy as np

from experiments.spatial_evidence_crossover.verify_rank import DIR, SPLITS, effect, read, sha, check_meta
from experiments.relation_origin.verify import DIR as ORIGIN


def check(split):
    z,c = check_meta(split,"parts","spatial_projection_parts","f3139ecafc521f39837235d1b6e3ec6c90f501bd")
    path = DIR/f"parts-{split}.npz"
    assert read(path.with_suffix(".json"))["zero_detail"]==[0,1]
    previous = DIR/f"rank-{split}.npz"
    old = ORIGIN/f"origins-{split}.npz"
    for f in (old,previous):
        assert read(f.with_suffix(".json"))["npz_sha256"]==sha(f)
    ratio = {}
    x = z["energy"]
    with np.load(path) as a, np.load(previous) as b, np.load(old) as g:
        for tag in ("class_id","source_id","query_index"):
            np.testing.assert_array_equal(a[tag],b[tag])
            np.testing.assert_array_equal(a[tag],g[tag])
        np.testing.assert_allclose(x[:,0],b["radius"][:,0]**2,atol=1e-6)
        print(split,"replay radius",abs(x[:,2:5]-b["radius"][:,2:5]).mean(0))
        assert abs(x[:,2:5]-b["radius"][:,2:5]).mean()<2e-6
        for a1,a2,base in (("magnitude","rest",0),("first_two","third",0),("leverage","interaction",3/48),
                           ("radial","residual",0)):
            np.testing.assert_allclose(x[:,:2],z[a1][:,:2]+z[a2][:,:2]+base,atol=2e-6)
        for key,mat in z.items():
            common,total = a[key+"_energy"]
            assert 0<=common<=total and total>0
            ratio[key] = common/total
            n = np.bincount(g["gallery_class"])[c]
            np.testing.assert_allclose(mat[:,3],1-(mat[:,5]-1)/(n-1),atol=2e-7)
            assert (mat[:,5]>=1).all() and (mat[:,6]>=mat[:,5]).all()
            print(split,key,"means",np.round(mat[:,:4].mean(0)*100,4),"hits",int((mat[:,6]<11).sum()),
                  "common",round(100*ratio[key],4))
        print(split,"both8",g["layer08"][:,3].mean(dtype=float)*100,(g["layer08"][:,5]<11).sum())
        ref = ORIGIN/f"profile-{split}.npz"
        assert read(ref.with_suffix(".json"))["npz_sha256"]==sha(ref)
        with np.load(ref) as prior:
            for tag in ("class_id","source_id","query_index"):
                np.testing.assert_array_equal(a[tag],prior[tag])
            within, overall = prior["drawing8_layer00_ranks"].T
            oldrows = 1-(within-1)/(n-1)
        print(split,"radial residual vs 0->8",effect(z["residual"][:,3]-oldrows,c))
        print(split,"block08",oldrows.mean()*100,(overall<11).sum(),
              "delta win",effect(x[:,3]-oldrows,c),
              "delta hits",effect((x[:,6]<11)*1.-(overall<11),c))
        print(split,"vs yy", effect(x[:,2]-b["yy"][:,2],c))
        more = (x[:,6]<11)&(overall>=11)
        print(split,"hits new",more.sum(),"lost",((x[:,6]>=11)&(overall<11)).sum())
    h1 = []
    for key in ("magnitude","texture","reverse","first_two","rest","residual","radial","wrong"):
        print(split,"energy minus",key,effect(x[:,2]-z[key][:,2],c))
        if key in ("magnitude","texture","reverse"):
            h1.append(x[:,2].mean()>z[key][:,2].mean())
    change = z["interaction"][:,2]-z["leverage"][:,2]
    print(split,"interaction vs leverage",effect(change,c))
    retain = (z["residual"][:,2]-.5).mean()/(x[:,2]-.5).mean()
    print(split,"retention",retain,"above chance",effect(z["residual"][:,2]-.5,c))
    return all(h1),bool(change.mean()>0),bool(ratio["residual"]<ratio["energy"] and retain>.5)


if __name__=="__main__":
    print("parts H1 H2 H3",[check(s) for s in SPLITS[:2]])
