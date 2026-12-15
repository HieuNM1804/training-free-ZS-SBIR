"""Audit the projected residual intervention, preserving the original panels and rows."""

import ast

import numpy as np

from experiments.residual_word_evidence.verify import OLD, ROOT, SPLITS, effect, read, replay, sha, summary


DIR = ROOT/"docs/results/conditional-name-residual/results"
KEYS = ("original", "outside", "whole", "conditional", "centered", "wrong_plane",
        "wrong_names", "reverse", "geometry")


def check(split, phase="pilot"):
    path, ref = DIR/f"conditional-{phase}-{split}.json", OLD/f"full-{split}.json"
    m, baseline = read(path), read(ref)
    assert m["commit"]=="3115b0fc68a815ed242a7ed458c3cc1074878631" and m["branch"]=="research/conditional-name-residual"
    assert m["phase"]==phase and tuple(m["keys"])==KEYS and m["error"]<1e-6
    for file in (path, ref):
        assert sha(file.with_suffix(".npz"))==read(file)["npz_sha256"]
    for k in ("split", "classes", "queries", "photos", "device", "coverage", "columns", "anchors", "bank", "seed"):
        assert m[k]==baseline[k]
    study = "experiments/conditional_name_residual/study.py"
    code = ast.parse((ROOT/study).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in code.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert plan==m["plan"]
    for key in (study, "tf_sbir/conditional_name_residual.py", "tf_sbir/residual_word_exchange.py"):
        assert key in m["sources"]
    for k, digest in m["sources"].items():
        assert digest==(baseline["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    with np.load(path.with_suffix(".npz")) as a, np.load(ref.with_suffix(".npz")) as old:
        replay(m, a, old)
        q = a["class_id"]
        if phase=="pilot":
            assert (np.bincount(q)==32).all()
        candidate, base = a["outside"], a["original"]
        np.testing.assert_allclose(candidate[:, 2:5]+a["reverse"][:, 2:5], 2*base[:, 2:5],
                                   atol=2e-7, rtol=1e-5)
        for k in KEYS:
            z, report = a[k], m["results"][k]
            assert len(z)==len(q)
            summary(z, report)
            np.testing.assert_allclose(report["win"], z[:, 5].mean(dtype=float))
            print(split, k, "AP P win", np.round([*report["ap_p"], report["win"]*100], 6),
                  "source within miss", report["source"], report["within"], report["misses"])
            if k!="outside":
                print(k, "delta AP", effect(candidate[:, 0]-z[:, 0], q),
                      "delta win", effect(candidate[:, 5]-z[:, 5], q))
        for k, flags in (("miss", lambda z:z[:, 1]==0), ("source", lambda z:z[:, -2]<11)):
            after, before = flags(candidate), flags(base)
            print(k, "new lost", (after & ~before).sum(), (~after & before).sum(),
                  "change", effect(after.astype(float)-before, q))
        return m["results"]


def decision(rows):
    def mean(k, field):
        return np.mean([r[k][field] for r in rows], axis=0)
    checks = {"AP": all(r["outside"]["ap_p"][0]>75 for r in rows),
              "average": mean("outside", "ap_p")[0]>=mean("original", "ap_p")[0],
              "top10": all(r["outside"]["source"]>=r["original"]["source"] for r in rows)}
    checks.update({k: bool(mean("outside", "win")>mean(k, "win"))
                   for k in ("original", "centered", "wrong_plane", "wrong_names")})
    print("gates", checks, "pass", all(checks.values()))
    return all(checks.values())


if __name__ == "__main__":
    decision([check(s) for s in SPLITS[:2]])
