"""Reproduce the full-data decision and test sources absent from the matched pilot."""

import ast

import numpy as np

from experiments.static_patch_read.verify import CANONICAL
from experiments.word_spatial_agreement.verify_condition import (DIR, PILOT as EARLIER, ROOT, SPLITS,
                                                                VARIANTS, read, sha, summary, effect,
                                                                check as pilot, decide)
from experiments.word_spatial_agreement.factors import fields


def attribution(z, labels):
    a, b, c, d = [fields(z[k]) for k in ("own", "shared", "conditional", "joint")]
    generic = ((b-a)+(d-c))/2
    specific = ((c-a)+(d-b))/2
    np.testing.assert_allclose(generic+specific, d-a, atol=1e-12)
    for j, name in enumerate(("AP", "win", "top10", "miss", "top_class")):
        print(name, "joint", effect(d[:, j]-a[:, j], labels),
              "generic", effect(generic[:, j], labels), "specific", effect(specific[:, j], labels),
              "interaction", effect((d-c-b+a)[:, j], labels))
    print("generic fraction win", generic[:, 1].mean()/(d[:, 1]-a[:, 1]).mean())
    for j, name in ((2, "hit"), (3, "miss")):
        new = d[:, j]>a[:, j]
        print("joint new", name, int(new.sum()), "shared", int(b[new, j].sum()), "conditional", int(c[new, j].sum()))


def check(split):
    path = DIR/f"condition-full-{split}.npz"
    dev = DIR/f"condition-pilot-{split}.npz"
    old = EARLIER/f"conditional-full-{split}.npz"
    ref = CANONICAL/f"strict-{split}.npz"
    m, earlier, prior = [read(f.with_suffix(".json")) for f in (path, old, dev)]
    for f in (path, dev, old, ref):
        assert sha(f)==read(f.with_suffix(".json"))["npz_sha256"]
    assert m["commit"]=="752c7320c61c6545044b39afe73ca7bd46fdafce" and m["phase"]=="full"
    assert m["keys"]==["locked_"+k for k in VARIANTS] and m["queries"]==m["panel"]
    for key in ("split", "columns", "seed", "device", "coverage", "queries", "photos", "classes",
                "anchors", "bank"):
        assert m[key]==earlier[key]==prior[key], key
    assert m["coverage"]==read(ref.with_suffix(".json"))["coverage"]
    assert m["branch"]==prior["branch"]=="research/word-spatial-agreement"
    script = "experiments/word_spatial_agreement/full.py"
    assert m["sources"]=={**prior["sources"], script:sha(ROOT/script)}
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert m["plan"]==plan and max(m["errors"])<2e-6 and 0<m["support"][0]<m["support"][1]<1
    print(split, "posterior", m["support"], m["errors"])
    with np.load(path) as a, np.load(dev) as b, np.load(old) as c, np.load(ref) as strong:
        ids, labels, src = b["query_index"], a["class_id"], a["source_id"]
        for key in ("query_index", "source_id", "class_id"):
            np.testing.assert_array_equal(a[key], c[key])
            np.testing.assert_array_equal(a[key][ids], b[key])
        for key in ("query_index", "class_id"):
            np.testing.assert_array_equal(a[key], strong[key])
        absent = ~np.isin(src, b["source_id"])
        assert (np.bincount(labels[absent])>0).all() and not absent[ids].any()
        print(split, "source complement", absent.sum(), len(np.unique(src[absent])))
        z, replay = {}, []
        for k in VARIANTS:
            tag = "locked_"+k
            row = z[k] = a[tag].astype(float)
            saved = m["results"][tag]
            summary(row, saved)
            np.testing.assert_allclose(saved["win"], row[:, 5].mean())
            assert len(row)==m["queries"] and row[:, 5].min()>=0 and row[:, 5].max()<=1
            err = abs(row[ids, :2]-b[tag][:, :2])
            replay.append([*err.max(0), *err.mean(0)])
            assert err.mean(0).max()<2e-5 and err.max()<.010001
            np.testing.assert_array_equal(row[ids, -2]<11, b[tag][:, -2]<11)
            print(split, k, "AP P win", np.round([*saved["ap_p"], 100*saved["win"]], 6),
                  "source within misses", saved["source"], saved["within"], saved["misses"])
        print("pilot replay peak and mean", np.max(replay, axis=0))
        diff = np.abs(z["own"][:, :2]-c["original"][:, :2])
        print("locked replay", diff.mean(0), diff.max(0))
        assert diff.mean(0).max()<2e-5 and diff.max()<.010001
        valid = abs(z["own"][:, 2])>1e-12
        mass = z["shared"][valid, 2]/(2*z["own"][valid, 2])
        np.testing.assert_allclose(z["joint"][valid, 2], 2*mass*z["conditional"][valid, 2], atol=1e-7)
        np.testing.assert_allclose(z["own"][valid, 2], mass*z["conditional"][valid, 2]+
                                   (1-mass)*z["opposite"][valid, 2], atol=1e-6)
        x = z["conditional"]
        for k in ("own", "joint", "outside", "opposite", "wrong_word", "previous"):
            other = z[k] if k in z else c["outside"]
            delta = x-other
            print(split, "vs", k, "AP", effect(delta[:, 0], labels), "win", effect(delta[:, 5], labels))
            if k=="own":
                print("absent AP", effect(delta[absent, 0], labels[absent]),
                      "win", effect(delta[absent, 5], labels[absent]))
        b1 = strong["B1-601"][:, 0]
        print(split, "strong B1", 100*b1.mean(dtype=float), effect(x[:, 0]-b1, labels))
        attribution(z, labels)
        return (m["results"], (x[absent]-z["own"][absent])[:, [0, 5]].mean(0),
                (x[:, 0]-c["outside"][:, 0]).mean())


def full_decision(rows):
    scores, complement, previous = zip(*rows, strict=True)
    def avg(k):
        return np.mean([r["locked_"+k]["ap_p"][0] for r in scores])
    cond = "locked_conditional"
    gate = dict(above=all(r[cond]["ap_p"][0]>75 for r in scores), previous=np.mean(previous)>0,
                complement=(np.mean(complement, axis=0)>0).all(),
                hits=sum(r[cond]["source"]-r["locked_own"]["source"] for r in scores)>0)
    for k in ("own", "joint", "outside"):
        gate["AP_"+k] = avg("conditional")>avg(k)
    for k in ("own", "opposite", "wrong_word"):
        gate["wins_"+k] = all(r[cond]["win"]>r["locked_"+k]["win"] for r in scores)
    print("average AP change", avg("conditional")-avg("own"), "vs previous", 100*np.mean(previous),
          "complement", 100*np.mean(complement, axis=0))
    print("pixel gate", {k:bool(v) for k, v in gate.items()}, "pass", all(gate.values()))
    return all(gate.values())


if __name__=="__main__":
    assert decide([pilot(s) for s in SPLITS[:2]])
    full_decision([check(s) for s in SPLITS[:2]])
