"""Audit locked spatial likelihoods and a change of posterior side, without torch."""

import ast

import numpy as np

from experiments.word_spatial_agreement.verify_condition import DIR, ROOT, SPLITS, effect, read, sha, summary


def check(split):
    path = DIR/f"side-pilot-{split}.npz"
    ref = DIR/f"condition-pilot-{split}.npz"
    m, prior = [read(f.with_suffix(".json")) for f in (path, ref)]
    for f, row in ((path, m), (ref, prior)):
        assert sha(f)==row["npz_sha256"]
    assert m["commit"]=="0f39477f89996d5d6947585b9d0957eabd997bcc"
    script = "experiments/word_spatial_agreement/side.py"
    module = "tf_sbir/spatial_condition_side.py"
    assert m["sources"]=={**prior["sources"], script:sha(ROOT/script), module:sha(ROOT/module)}
    for key in ("branch", "phase", "seed", "panel", "split", "device", "columns", "classes", "queries",
                "photos", "coverage", "anchors", "bank"):
        assert m[key]==prior[key], key
    assert m["keys"]==["own", "joint", "photo", "sketch", "opposite", "shuffled"]
    assert m["arms"]==["photo", "sketch"]
    assert m["fields"]==["peak", "diversity", "observation", "change", "bound", "absolute", "tv", "collision"]
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert m["plan"]==plan and max(m["errors"])<2e-6 and min(m["support"])>0
    print(split, "support and errors", m["support"], m["errors"])
    with np.load(path) as a, np.load(ref) as b:
        labels = a["class_id"]
        for k in ("class_id", "source_id", "query_index"):
            np.testing.assert_array_equal(a[k], b[k])
        assert len(labels)==m["panel"] and (np.bincount(labels)==32).all()
        for key in m["keys"]:
            row, saved = a[key].astype(float), m["results"][key]
            summary(row, saved)
            np.testing.assert_allclose(row[:, 5].mean(), saved["win"])
            print(split, key, np.round([*saved["ap_p"], saved["win"]*100], 6),
                  saved["source"], saved["within"], saved["misses"])
        for key, old in (("own", "own"), ("joint", "joint"), ("photo", "conditional")):
            refrow = b["locked_"+old]
            diff = abs(a[key][:, :2]-refrow[:, :2])
            print("replay", key, diff.max(0), diff.mean(0))
            assert diff.max()<.010001 and diff.mean(0).max()<2e-5
            np.testing.assert_array_equal(a[key][:, -2]<11, refrow[:, -2]<11)
        radius, z = a["radius"].astype(float), a["posterior"]
        assert z.shape==(len(labels), 2, 8) and np.isfinite(z).all()
        assert radius.min()>=0 and radius.max()<1.00001
        angle = np.arcsin(np.minimum(radius, 1))/np.pi
        print(split, "radius mean/percentiles", radius.mean(), np.percentile(radius, [10, 50, 90]))
        geom = b["locked_base"][:, 2].astype(float)
        for j, arm in enumerate(m["arms"]):
            peak, gini, obs, change, bound, absolute, tv, w = z[:, j].T
            assert np.all((peak>=1/601-1e-8)&(peak<=1))
            assert (gini>=-1e-12).all() and (gini<=1-peak**2+1e-12).all()
            assert (abs(obs-.5)<=angle+1e-5).all() and (obs>0).all()
            np.testing.assert_allclose(abs(change), absolute, atol=1e-12)
            assert (absolute<=tv+1e-10).all() and (absolute<=bound+1e-5).all()
            assert (tv<=gini*angle/obs+1e-5).all()
            assert (bound<=z[:, 1-j, 0]*gini*angle/obs+1e-9).all()
            for key, expected in (("own", w), (arm, w+change), ("joint", 2*obs*(w+change))):
                np.testing.assert_allclose(geom*expected, a[key][:, 2], atol=2e-6)
            print(split, arm, "means", np.round(z[:, j].mean(0), 7),
                  "p10/50/90 abs shift", np.percentile(absolute, [10, 50, 90]))
        np.testing.assert_allclose(z[:, 0, 7], z[:, 1, 7], atol=1e-12)
        joint = z[:, :, 2]*(z[:, :, 7]+z[:, :, 3])
        np.testing.assert_allclose(joint[:, 0], joint[:, 1], atol=1e-12)
        np.testing.assert_allclose(geom*z[:, 1, 7], a["sketch"][:, 2]*z[:, 1, 2]+
                                   (1-z[:, 1, 2])*a["opposite"][:, 2], atol=2e-6)
        h1 = []
        for idx in (1, 6, 5):
            delta = z[:, 1, idx]-z[:, 0, idx]
            print(split, m["fields"][idx], "sketch minus photo x100", effect(delta, labels))
            h1.append(delta.mean()>0)
        wins = []
        for key in ("photo", "shuffled", "opposite", "own", "joint"):
            delta = a["sketch"].astype(float)-a[key]
            print(split, "sketch minus", key, "AP", effect(delta[:, 0], labels),
                  "win", effect(delta[:, 5], labels))
            if key in ("photo", "shuffled", "opposite"):
                wins.append(delta[:, 5].mean()>0)
        return all(h1), all(wins)


if __name__=="__main__":
    results = [check(s) for s in SPLITS[:2]]
    print("H1 and H2 by split", results, "both splits", np.all(results, axis=0))
