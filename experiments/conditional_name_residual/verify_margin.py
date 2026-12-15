"""Check all-gallery source win identities and the change of marginal contribution."""

import ast

import numpy as np

from experiments.conditional_name_residual.verify import DIR, SPLITS, ROOT, effect, read, sha

STRATA = ("same", "source_weighted", "strongest")
FIELDS = ("whole", "context", "base", "updated", "word", "word_update", "geometry",
          "geometry_update", "favorable", "adverse", "rescued", "lost", "both_positive",
          "same_sign", "same_adjust", "mean_context_delta", "roundoff")


def report(title, x, q):
    d = {k:x[:, j] for j, k in enumerate(FIELDS)}
    change = d["updated"]-d["base"]
    zero = d["context"]-.5
    word = d["word_update"]-d["word"]
    geo = d["geometry_update"]-d["geometry"]
    by_word = ((word-zero)+(change-geo))/2
    by_geo = ((geo-zero)+(change-word))/2
    np.testing.assert_allclose(by_word+by_geo, change-zero, atol=1e-12)
    np.testing.assert_allclose(change, d["rescued"]-d["lost"], atol=1e-12)
    np.testing.assert_allclose(d["same_adjust"]-d["base"], d["favorable"]-d["adverse"], atol=1e-12)
    assert (d["rescued"]<=d["favorable"]+d["roundoff"]+1e-12).all()
    assert (d["lost"]<=d["adverse"]+d["roundoff"]+1e-12).all()
    rates = [d["rescued"].mean()/d["favorable"].mean(), d["lost"].mean()/d["adverse"].mean()]
    print(title, "means", dict(zip(FIELDS, np.round(x.mean(0)*100, 6).tolist(), strict=True)))
    print(title, "fractions crossing", np.round(rates, 6))
    for k, v in (("alone", zero), ("on W", word), ("on G", geo), ("on WG", change),
                 ("contribution W", by_word), ("contribution G", by_geo), ("W minus G", by_word-by_geo),
                 ("context minus whole", d["context"]-d["whole"])):
        print(title, k, effect(v, q))
    return max(rates)<.5, zero.mean()>change.mean(), by_word.mean()<by_geo.mean()


def check(s):
    path, reference = DIR/f"margin-full-{s}.json", DIR/f"conditional-full-{s}.json"
    m, ref = read(path), read(reference)
    assert m["commit"]=="d8ff4505c0912c61cd5d769aaa5bbb6d07c29189" and tuple(m["strata"])==STRATA
    assert tuple(m["fields"])==FIELDS and m["error"]<1e-12 and m["k"]==(100 if s=="sketchy_1" else 200)
    for f in (path, reference):
        assert sha(f.with_suffix(".npz"))==read(f)["npz_sha256"]
    for k in ("branch", "seed", "split", "queries", "classes", "photos", "panel", "device",
              "coverage", "anchors", "bank", "phase"):
        assert m[k]==ref[k]
    study = "experiments/conditional_name_residual/margin.py"
    tree = ast.parse((ROOT/study).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert plan==m["plan"]
    assert study in m["sources"] and "tf_sbir/conditional_name_margin.py" in m["sources"]
    for k, h in m["sources"].items():
        assert h==(ref["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    with np.load(path.with_suffix(".npz")) as a, np.load(reference.with_suffix(".npz")) as b:
        for k in ("query_index", "source_id", "class_id"):
            np.testing.assert_array_equal(a[k], b[k])
        q, src, z = a["class_id"], a["source_id"], a["margins"]
        assert z.shape==(len(q), len(STRATA), 1+len(FIELDS)) and np.isfinite(z).all()
        assert z[:, :, 0].min()>0 and (z[:, :, 0]%1==0).all()
        assert z[:, :, 1:-2].min()>=0 and z[:, :, 1:-2].max()<=1+1e-12
        np.testing.assert_array_equal(z[:, 2, 0], np.minimum(z[:, 0, 0], m["k"]))
        np.testing.assert_array_equal(z[:, 1, 0], np.bincount(q)[q]-np.bincount(src)[src])
        for name, tag in (("base", "original"), ("updated", "outside"), ("geometry", "geometry")):
            err = abs(z[:, 0, 1+FIELDS.index(name)]-b[tag][:, 5])
            print(s, name, "replay mean absolute error", err.mean(), err.max())
            assert err.mean()<2e-5 and err.max()<.01
        tests = []
        for j, name in enumerate(STRATA):
            x = z[:, j]
            assert int(x[:, 0].sum())==m["results"][name]["pairs"]
            np.testing.assert_allclose(x[:, 1:].mean(0), m["results"][name]["mean"], atol=1e-10)
            tests.append(report(s+" "+name, x[:, 1:], q))
        return tests


if __name__=="__main__":
    print("suppressed, attenuated, W larger loss", [check(s) for s in SPLITS[:2]])
