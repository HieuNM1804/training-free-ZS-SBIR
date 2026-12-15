"""Audit the Gaussian and displaced-origin diagnostics separately from model selection."""

from experiments.conditional_spatial_axis.verify import DIR, INDEX, ROOT, SPLITS, effect, read, sha, summary

import ast
import numpy as np


def check(split):
    file = DIR/f"origin-{split}.npz"
    control = DIR/f"vote-pilot-{split}.npz"
    full = INDEX/f"parts-{split}.npz"
    m,a,b = [read(path.with_suffix(".json")) for path in (file,control,full)]
    for meta,f in ((m,file),(a,control),(b,full)):
        assert meta["npz_sha256"]==sha(f)
    assert m["commit"]=="afeeb852cbc175b27a4abdb7079fd80e6305cc4c"
    assert m["capture_commit"]=="579f3402367fc4955b2cc3bd698f2d64c0418789"
    assert m["branch"]=="research/conditional-spatial-axis" and m["panel"]==a["panel"]
    assert m["models"]==["dictionary","center","spherical","covariance","displaced","shifted","mean_axis"]
    for key in ("tensors","seed","anchors","bank","device","encoder_commit","coverage","queries","photos","classes"):
        assert m[key]==a[key]==b[key]
    for k,v in m["sources"].items():
        assert v==(a["sources"]["checkpoint"] if k=="checkpoint" else sha(ROOT/k)),k
    script = "experiments/conditional_spatial_axis/null_capture.py"
    assert {script,"experiments/conditional_spatial_axis/null_probe.py","tf_sbir/spatial_axis_null.py",
            "tf_sbir/contrast_direction_law.py"}.issubset(m["sources"])
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
             and isinstance(node.targets[0],ast.Name) and node.targets[0].id=="PLAN"]
    assert m["inquiry"]==plan and max(m["matrix_replay"])<1e-5 and max(m["error"])<1e-5
    print(split,"errors",m["matrix_replay"],m["error"])
    with np.load(file) as z,np.load(control) as old,np.load(full) as geo:
        ids,c = z["pilot"],z["class_id"]
        for k in ("query_index","source_id","class_id"):
            np.testing.assert_array_equal(z[k],geo[k])
            np.testing.assert_array_equal(z[k][ids],old[k])
        error = z["errors"].astype(float)
        assert error.shape==(m["photos"],7) and np.isfinite(error).all()
        assert error[:,0].max()==0 and error.min()>=0 and error.max()<2.0001
        power = geo["energy"][:,0]
        for i,k in enumerate(m["models"]):
            d,y = z[k].astype(float),z["pilot_"+k].astype(float)
            assert len(d)==m["queries"] and len(y)==m["panel"]
            assert np.isfinite(d).all() and np.isfinite(y).all()
            assert (d[:,0]<=power+2e-6).all() and (d[:,0]>=-power*.5-2e-6).all()
            assert d[:,2:].min()>=0 and d[:,2:].max()<=1
            np.testing.assert_allclose(d[:,2]*198,np.rint(d[:,2]*198),atol=2e-5,rtol=0)
            saved = m["results"][k]
            summary(y,saved)
            np.testing.assert_allclose(y[:,5].mean(),saved["win"])
            np.testing.assert_allclose(y[:,2],old["locked_own"][:,2]*(1+d[ids,0]),atol=2e-6)
            print(split,k,"mse",round(error[:,i].mean(),6),"wins",effect(d[:,2]-.5,c),
                  "all",round(d[:,3].mean()*100,4),"pilot",np.round([*saved["ap_p"],saved["win"]*100],5),
                  saved["source"],saved["misses"])
        diff = abs(z["pilot_dictionary"][:,:2]-old["locked_permutation_mean"][:,:2])
        print(split,"permutation mean replay",diff.max(0),diff.mean(0))
        assert diff.mean(0).max()<2e-5 and diff.max()<.010001
        np.testing.assert_array_equal(z["pilot_dictionary"][:,-2]<11,old["locked_permutation_mean"][:,-2]<11)
        iso,cov,disp,both = error[:,2:6].T
        move = ((iso-disp)+(cov-both))/2
        shape = ((iso-cov)+(disp-both))/2
        np.testing.assert_allclose(shape+move,iso-both)
        print(split,"move/shape",move.mean(),shape.mean(),"fraction move wins",np.mean(move>shape))
        base = z["dictionary"][:,2].astype(float)-.5
        use = z["shifted"][:,2].astype(float)-.5
        delta = use-(z["spherical"][:,2].astype(float)-.5)
        print(split,"retention",use.mean()/base.mean(),"over spherical",effect(delta,c),
              "over empirical",effect(use-base,c))
        return bool(both.mean()<min(iso.mean(),cov.mean())),bool(move.mean()>shape.mean()),bool(
            base.mean()>0 and use.mean()>.5*base.mean() and delta.mean()>0)


if __name__=="__main__":
    print("origin H1 H2 H3",[check(s) for s in SPLITS[:2]])
