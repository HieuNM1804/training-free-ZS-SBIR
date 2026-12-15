"""Verify the panel, frozen inference replay, match counts and retained contrasts."""

import ast

import numpy as np

from experiments.static_patch_read.verify import ROOT, DIR as OLD, SPLITS, read, sha, effect, summary

DIR = ROOT/"docs/results/residual-word-evidence/results"
STRATA = ("head", "same_score", "same_posterior", "same_photo", "source", "same_word_source")
COLUMNS = ("count", "span", "residual", "chance", "excess", "ceiling", "whole", "posterior", "photo_mass")


def provenance(p, reference, module, commit):
    m, baseline = read(p), read(reference)
    assert m["branch"] == "research/residual-word-evidence" and m["commit"] == commit
    for infile in (p, reference):
        assert sha(infile.with_suffix(".npz")) == read(infile)["npz_sha256"]
    for k in ("split", "classes", "queries", "photos", "coverage", "bank", "anchors", "device", "seed"):
        assert m[k] == baseline[k]
    code = f"experiments/residual_word_evidence/{module}.py"
    tree = ast.parse((ROOT/code).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "PLAN"]
    assert m["plan"] == plan
    assert code in m["sources"] and "tf_sbir/residual_word_evidence.py" in m["sources"]
    for k, h in m["sources"].items():
        assert h == (baseline["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    return m


def replay(m, a, old):
    ids = np.flatnonzero(old["pilot"]) if m["phase"] == "pilot" else np.arange(m["queries"])
    for k in ("query_index", "class_id", "source_id"):
        np.testing.assert_array_equal(a[k], old[k][ids])
    assert len(ids) == m["panel"]
    err = abs(a["original"][:, :2]-old["combined_static"][ids, :2])
    print(m["split"], "replay", err.mean(0), err.max(0))
    assert err.mean(0).max() < 2e-5 and err.max() < .010001
    np.testing.assert_array_equal(a["original"][:, 1]==0, old["combined_static"][ids, 1]==0)


def check(split):
    p, reference = DIR/f"diagnose-pilot-{split}.json", OLD/f"full-{split}.json"
    m = provenance(p, reference, "study", "dda0d03bbdce0f1aa6013a1dead77fbb335097f4")
    assert m["phase"] == "pilot" and m["k"] == (100 if split == "sketchy_1" else 200)
    assert tuple(m["strata"]) == STRATA and tuple(m["columns"]) == COLUMNS
    with np.load(p.with_suffix(".npz")) as a, np.load(reference.with_suffix(".npz")) as old:
        replay(m, a, old)
        summary(a["original"], m["original"])
        q, x = a["class_id"], a["audit"]
        assert (np.bincount(q)==32).all()
        assert x.shape == (len(q), len(STRATA), len(COLUMNS)) and np.isfinite(x).all()
        assert (x[:, :, :2]>=0).all() and (x[:, :, 0]%1==0).all()
        assert (x[:, 0, 0]<=m["k"]).all() and (x[:, 1:4, 0]<=x[:, :1, 0]).all()
        assert (x[:, 5, 0]<=x[:, 4, 0]).all() and (x[:, [0, 4], 0]>0).all()
        assert (x[x[:, :, 0]==0]==0).all()
        assert np.abs(x[:, :, [2, 3, 5, 6, 7, 8]]).max()<=1+1e-12
        np.testing.assert_allclose(x[:, :, 2]-x[:, :, 3], x[:, :, 4], atol=1e-12)
        gates = []
        for j, name in enumerate(STRATA):
            ok = x[:, j, 0]>0
            z, labels = x[ok, j], q[ok]
            r = m["results"][name]
            assert ok.sum()==r["queries"] and z[:, 0].sum()==r["pairs"]
            np.testing.assert_allclose(z[:, 1:].mean(0), r["averages"], atol=1e-10)
            print(split, name, "queries, rows, classes", len(z), int(z[:, 0].sum()), len(np.unique(labels)),
                  "width", round(z[:, 1].mean(), 7), "all means", np.round(z[:, 2:].mean(0), 6))
            print(name, "BC", effect(z[:, 2], labels, 1), "excess", effect(z[:, 4], labels, 1),
                  "whole", effect(z[:, 6], labels, 1))
            if j in (1, 2, 3):
                gates.append(ok.mean()>=.5 and z[:, 2].mean()>0 and z[:, 4].mean()>0)
        return all(gates)


if __name__ == "__main__":
    print("Intervention supported", all([check(s) for s in SPLITS[:2]]))
