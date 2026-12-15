"""Verify the paired crossover including clean source strata and pilot replay."""

import ast
import re

import numpy as np

from experiments.word_spatial_agreement.verify_condition import (ROOT, SPLITS, read, sha, effect,
                                                                DIR as PREVIOUS)

DIR = ROOT/"docs/results/spatial-evidence-crossover/results"


def values(file):
    tree = ast.parse(file.read_text(encoding="utf-8"))
    return {node.targets[0].id:ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, (ast.Tuple, ast.Constant))}


def verify(split):
    files = (DIR/f"probe-{split}.npz", PREVIOUS/f"condition-full-{split}.npz",
             PREVIOUS/f"side-pilot-{split}.npz")
    m, full, pilot = [read(f.with_suffix(".json")) for f in files]
    for path, meta in zip(files, (m, full, pilot), strict=True):
        assert sha(path)==meta["npz_sha256"]
    assert m["encoder_commit"]=="621273d1524074559d71441868d068a0a2e6ce4e"
    assert m["commit"]=="077dd73c61ecc3401fdb1b0cb1feadf251db62b6"
    assert m["branch"]=="research/spatial-evidence-crossover"
    for field in ("split", "classes", "queries", "photos", "coverage", "seed", "device", "bank", "anchors"):
        assert m[field]==full[field]==pilot[field], field
    assert sorted(m["tensors"])==["photo", "sketch"]
    assert all(re.fullmatch("[0-9a-f]{64}", digest) for digest in m["tensors"].values())
    for key, digest in m["sources"].items():
        assert digest==(pilot["sources"]["checkpoint"] if key=="checkpoint" else sha(ROOT/key)), key
    d = "experiments/spatial_evidence_crossover/"
    assert {d+"encode.py", d+"study.py", "tf_sbir/spatial_evidence_crossover.py"}.issubset(m["sources"])
    assert all(m["sources"][k]==h for k, h in pilot["sources"].items())
    expected = {**values(ROOT/d/"encode.py"), **values(ROOT/d/"study.py")}
    for key in ("plan", "analysis", "branch", "groups", "laws", "ranks", "controls", "columns"):
        assert m[key]==(list(expected[key.upper()]) if isinstance(m[key], list) else expected[key.upper()])
    with np.load(files[0]) as z, np.load(files[1]) as f, np.load(files[2]) as p:
        ids = p["query_index"]
        for key in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(z[key], f[key])
            np.testing.assert_array_equal(z[key][ids], p[key])
        c, src, gl = z["class_id"], z["source_id"], z["photo_class"]
        n = len(c)
        np.testing.assert_array_equal(gl[src], c)
        a, r, h = [z[k].astype(float) for k in ("response", "controls", "shift")]
        assert a.shape==(n,2,7,3) and r.shape==(n,4,6) and h.shape==(n,2)
        assert np.isfinite(a).all() and np.isfinite(r).all() and np.isfinite(h).all()
        assert a.min()>=0 and a.max()<=1 and np.all(a[...,2]>0)
        ii = [0,1,6,3,6,3]
        jj = [0,1,6,3,3,6]
        np.testing.assert_allclose(np.log(a[:,1,jj,2]/a[:,0,ii,2]), r[:,0], atol=2e-6)
        for j, (i, k) in enumerate(((1,3),(0,6))):
            for field, original in enumerate((1,6,2)):
                np.testing.assert_allclose(a[ids,i,k,field],p["posterior"][:,j,original],atol=3e-6)
            np.testing.assert_allclose(h[ids,j], p["posterior"][:,j,3], atol=3e-6)
        w = f["locked_own"][:,2].astype(float)
        valid = np.abs(w)>1e-10
        np.testing.assert_allclose(f["locked_conditional"][valid,2], w[valid]+
                                   h[valid,0]*f["locked_base"][valid,2], atol=2e-6)
        counts = np.bincount(gl)
        src_counts = np.bincount(gl[np.unique(src)], minlength=len(counts))
        ns, no = src_counts[c]-1, counts[c]-src_counts[c]
        ok = (ns>0)&(no>0)
        print(split, n, len(np.unique(src)), "both strata", ok.sum())
        for key in m["ranks"]:
            x = z[key].astype(float)
            assert x.shape==(n,7) and np.isfinite(x[:,:3]).all()
            for j, den in ((2,ns+no), (4,ns), (6,no)):
                assert np.array_equal(np.isfinite(x[:, j]),den>0)
                y = x[den>0,j]
                assert (y>=0).all() and (y<=1).all()
                doubled = 2*y*den[den>0]
                np.testing.assert_allclose(doubled,np.rint(doubled),atol=.001,rtol=0)
            mix = (x[ok,3:5]*ns[ok,None]+x[ok,5:7]*no[ok,None])/(ns+no)[ok,None]
            np.testing.assert_allclose(mix,x[ok,1:3],atol=2e-6)
        np.testing.assert_allclose(z["photo"][:,0], a[:,1,3,2], atol=2e-6)
        np.testing.assert_allclose(z["sketch"][:,0], a[:,0,6,2], atol=2e-6)
        np.testing.assert_allclose(z["ratio"][:,0], r[:,0,4], atol=2e-6)
        np.testing.assert_allclose(z["reverse"][:,0], r[:,1,4], atol=2e-6)
        for j in (0,1,3,5):
            np.testing.assert_allclose(z["difference"][:,j], z["ratio"][:,j]-z["reverse"][:,j],
                                       atol=2e-6, equal_nan=True)
        return analyze(split, c, a, r, h, {k:z[k].astype(float) for k in m["ranks"]},
                       m, src, np.isin(src, p["source_id"]))


def analyze(split, c, a, r, h, ranks, m, src, earlier):
    print("mean absolute shift", abs(h).mean(0), abs(h[:,1]).mean()/abs(h[:,0]).mean())
    tests = []
    for j, metric in enumerate(("Gini", "TV")):
        q, g = a[:,0,:,j], a[:,1,:,j]
        total = q[:,6]-g[:,3]
        reader = ((q[:,6]-q[:,3])+(g[:,6]-g[:,3]))/2
        image = ((q[:,6]-g[:,6])+(q[:,3]-g[:,3]))/2
        np.testing.assert_allclose(reader+image,total)
        print(split, metric, "means x100", np.round(100*np.stack([q.mean(0),g.mean(0)]),4))
        print(metric, "locked", effect(total,c), "reader", effect(reader,c),
              "image", effect(image,c), "fraction", reader.mean()/total.mean())
        print(metric, "native common d/p", effect(q[:,0]-g[:,0],c), effect(q[:,1]-g[:,1],c))
        avg = (q+g)/2
        parts = np.stack([avg[:,s]-avg[:,t] for s,t in ((2,3),(5,2),(6,5))],1)
        np.testing.assert_allclose(parts.sum(1),reader)
        print(metric, "prompt -> prior fusion -> patches", [effect(d,c).tolist() for d in parts.T])
        tests.append(total.mean()>0 and reader.mean()>total.mean()/2)
    print(split, "log ratio x100", np.round(r.mean(0)*100,4))
    for k in range(4):
        print(split, m["controls"][k], "native d/p, locked", *[effect(r[:,k,j],c) for j in (0,1,4)])
    balance = (r[:,0,:2]-r[:,1,:2])/2
    same = (r[:,0,:2]+r[:,1,:2])/2
    print(split, "antisymmetric and retained", balance.mean(0)*100,same.mean(0)*100)
    tests.append((r[:,0,:2].mean(0)>0).all() and (r[:,1,:2].mean(0)<0).all())
    for name, x in ranks.items():
        print(split, name, "mean", np.round(np.nanmean(x,0)*100,4),
              "wins vs chance", effect(x[:,2]-.5,c), "source stratum", effect(x[:,4]-.5,c))
    tests.append(ranks["ratio"][:,4].mean()>.5)
    for other in ("photo", "shuffle", "reverse", "difference"):
        change = ranks["ratio"]-ranks[other]
        print(split, "ratio vs", other, "wins", effect(change[:,2],c),
              "source stratum", effect(change[:,4],c))
    ids, inverse, number = np.unique(src,return_inverse=True,return_counts=True)
    print(split, "sources outside pilot", (~earlier).sum())
    for name in ("ratio","photo","shuffle","difference"):
        d = ranks[name][:,4]-.5
        print(split,name,"source-weighted",effect(np.bincount(inverse, weights=d)/number,
                                                 c[np.unique(src,return_index=True)[1]]),
              "new sources", effect(d[~earlier],c[~earlier]))
    return all(tests[:2]), bool(tests[2]), bool(tests[3])


if __name__=="__main__":
    print("H1 H2 H3", [verify(s) for s in SPLITS[:2]])
