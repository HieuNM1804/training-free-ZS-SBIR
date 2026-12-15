"""Separate paired spread effects from cohort and cutoff differences."""

import ast

import numpy as np

from experiments.name_concentration_origin.verify_intervene import (
    DIR, ROOT, STATIC, SPLITS, effect, read, sha, summary)

KEYS = ("arm00", "arm01", "arm14", "arm15")


def check(s):
    p = DIR/f"spread-full-{s}.json"
    prior = DIR/f"intervene-pilot-{s}.json"
    raw = DIR/f"factors-full-{s}.json"
    reference = STATIC/f"full-{s}.json"
    m, old = read(p), read(prior)
    for path in (p, prior, raw, reference):
        assert sha(path.with_suffix(".npz"))==read(path)["npz_sha256"]
    assert m["phase"]=="full" and m["panel"]==m["queries"] and m["error"]<1e-6
    assert m["commit"]=="2ce2b5194771da7963f9bbbde1fe35657f68a183" and tuple(m["keys"])==KEYS
    for k in ("branch", "seed", "classes", "split", "coverage", "queries", "photos", "device",
              "anchors", "bank", "columns"):
        assert m[k]==old[k]
    study = "experiments/name_concentration_origin/full.py"
    assert study in m["sources"] and "tf_sbir/name_concentration_intervention.py" in m["sources"]
    for k, h in m["sources"].items():
        assert h==(old["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    tree = ast.parse((ROOT/study).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert plan==m["plan"]
    with np.load(p.with_suffix(".npz")) as a, np.load(prior.with_suffix(".npz")) as pilot, np.load(
            reference.with_suffix(".npz")) as ref, np.load(raw.with_suffix(".npz")) as factors:
        q, src = a["class_id"], a["source_id"]
        ids = np.flatnonzero(ref["pilot"])
        mask = ~np.isin(src, src[ids])
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], ref[k])
            np.testing.assert_array_equal(a[k], factors[k])
            np.testing.assert_array_equal(a[k][ids], pilot[k])
        err = abs(a["arm15"][:, :2]-ref["combined_static"][:, :2])
        print(s, "replay", err.mean(0), err.max(0), m["error"])
        assert err.mean(0).max()<2e-5 and err.max()<.010001
        cells = {}
        for key in KEYS:
            values = a[key]
            summary(values, m["results"][key])
            np.testing.assert_allclose(values[:, 5].mean(dtype=float), m["results"][key]["win"])
            diff = abs(values[ids, :2]-pilot[key][:, :2])
            assert diff.mean(0).max()<2e-5 and diff.max()<.010001
            z = a[key+"_sums"]
            assert z.shape==(len(q), 4) and np.isfinite(z).all() and (z>=0).all()
            assert (z[:, 0]<=z[:, 1]).all() and (z[:, 2]<=z[:, 3]).all()
            assert (z[:, 3]<=200).all() and (z[:, 1:4:2]%1==0).all()
            np.testing.assert_array_equal(z[:, 1], a["arm15_sums"][:, 1])
            full, head = z[:, 0]/z[:, 1], z[:, 2]/z[:, 3].clip(min=1)
            np.testing.assert_allclose((full if s=="sketchy_1" else head), values[:, 0], atol=1e-6)
            if s=="sketchy_2":
                np.testing.assert_allclose(z[:, 3]/200, values[:, 1], atol=1e-6)
            cells[key] = np.column_stack((full, head, values[:, 0], values[:, 1], values[:, 5],
                                          values[:, 1]==0, values[:, -2]<11))
            print(s, key, "all prefix official precision win miss source", np.round(100*cells[key].mean(0), 6))
        native = cells["arm01"]-cells["arm00"]
        locked = cells["arm15"]-cells["arm14"]
        for tag, changes in (("native", native), ("locked", locked), ("interaction", locked-native)):
            for panel, active in (("all", np.ones(len(q), dtype=bool)), ("new_source", mask)):
                x, labels = changes[active], q[active]
                print(s, tag, panel, len(x), np.round(100*x.mean(0), 6))
                print(s, tag, panel, "AP", effect(x[:, 2], labels), "win", effect(x[:, 4], labels),
                      "miss", effect(x[:, 5], labels))
        # For each fixed gap and tail, lowering logit spread strictly increases A.
        # Compare spread changes under the observed locked gap and tail.
        levels = factors["levels"]
        change = levels[:, 0, 0, 1]-levels[:, 4, 0, 1]
        print(s, "smaller locked spread", int((change>0).sum()), "of", len(q),
              "A gain native to locked", effect(levels[:, 4, 0, 0]-levels[:, 0, 0, 0], q))
        return m, q, locked, native, mask, change


def contrast(rows, shared, mode):
    common = sorted(set(rows[0][0]["classes"]) & set(rows[1][0]["classes"]))
    assert len(common)==4
    for k in common:
        assert rows[0][0]["paths_sha"][k]==rows[1][0]["paths_sha"][k]
    changes, ids = [], []
    for m, q, locked, native, _, _ in rows:
        by_class = np.array(m["classes"])[q]
        use = np.concatenate([np.flatnonzero(by_class==k) for k in common]) if shared else np.arange(len(q))
        ids.append(by_class[use])
        changes.append((locked if mode=="locked" else native)[use, :2])
    if shared:
        assert len(ids[0])==2231
        np.testing.assert_array_equal(*ids)
    a, b = changes
    # First and second columns correspond to full-gallery precision sums and top-200 sums.
    cutoff = (a[:, 1]-a[:, 0]).mean()/2+(b[:, 1]-b[:, 0]).mean()/2
    cohort = b.mean()-a.mean()
    total = b[:, 1].mean()-a[:, 0].mean()
    np.testing.assert_allclose(cutoff+cohort, total, atol=1e-11)
    print(mode, "shared" if shared else "all", "matrix", np.round(100*np.array([a.mean(0), b.mean(0)]), 6),
          "total cutoff cohort", np.round(100*np.array([total, cutoff, cohort]), 6))
    if shared:
        for k in common:
            mask = ids[0]==k
            print(mode, k, int(mask.sum()), np.round(100*np.r_[a[mask].mean(0), b[mask].mean(0)], 6))
        print(mode, "shared cutoff", effect(((a[:, 1]-a[:, 0])+(b[:, 1]-b[:, 0]))/2, ids[0]),
              "gallery", effect((b-a).mean(1), ids[0]))


if __name__=="__main__":
    rows = [check(s) for s in SPLITS[:2]]
    for shared in (False, True):
        for mode in ("locked", "native"):
            contrast(rows, shared, mode)
    print("all and source-disjoint AP gains with locked shape",
          [bool(v[:, 2].mean()>0 and v[o, 2].mean()>0) for _, _, v, _, o, _ in rows])
