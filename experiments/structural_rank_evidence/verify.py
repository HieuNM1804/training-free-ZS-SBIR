"""Check the rank model, all three empirical populations and the sparse retrieval archives."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, paired, read, sha


FOLDER = ROOT/"docs/results/structural-rank-evidence/results"
EARLIER = ROOT/"docs/results/patch-relation-geometry/results"
SEEN = ROOT/"docs/results/layernorm-fiber/results-standard-rows/input-audit.json"
N = 4096


def check(file):
    meta = read(file)
    assert meta["device"] == "Tesla T4" and meta["branch"] == "research/structural-rank-evidence"
    assert re.fullmatch("[0-9a-f]{40}", meta["commit"])
    for rel, value in meta["sources"].items():
        assert value == (read(EARLIER/"capture-0.json")["sources"]["checkpoint"]
                         if rel == "checkpoint" else sha(ROOT/rel)), rel
    assert meta["bank"] == read(SEEN)["anchors"]["bank_sha256"]
    if "split" in meta:
        assert meta["npz_sha256"] == sha(file.with_suffix(".npz"))
        assert meta["reference"] == sha(FOLDER/"reference.json")
        prior = read(EARLIER/f"cross-{meta['split']}.json")
        assert meta["classes"] == prior["classes"] and meta["coverage"] == prior["coverage"]
        assert meta["photos"] == prior["photos"]
    return meta


def ci(change, labs):
    out = paired(100*np.asarray(change, dtype=float), labs)
    return np.round([out["mean"], *out["class_ci"]], 5)


def metrics(mat, record, n):
    assert mat.shape == (n, 5) and np.isfinite(mat).all()
    assert ((mat[:, :2]>=0) & (mat[:, :2]<=1)).all()
    assert (mat[:, 2]>=1).all() and (mat[:, 2]<=mat[:, 3]).all()
    np.testing.assert_allclose(mat[:, :2].mean(0, dtype=float)*100, record["metrics"])
    np.testing.assert_allclose(mat[:, 4].mean(dtype=float)*100, record["top1"])
    assert (mat[:, 1]==0).sum() == record["misses"]
    assert (mat[:, 2]<11).sum() == record["within10"]
    assert (mat[:, 3]<11).sum() == record["all10"]
    assert (mat[:, 3]==1).sum() == record["all1"]


def audit():
    ref = check(FOLDER/"reference.json")
    assert ref["rows"] == N and not ref["used_seen_sketches"] and not ref["used_labels"]
    pilots = [FOLDER/f"pilot-{s}.json" for s in SPLITS[:2]]
    scores = [check(f)["results"] for f in pilots]
    for split in SPLITS[:2]:
        n, m = PROTOCOL[split]
        with np.load(EARLIER/f"margins-{split}.npz") as prev:
            labs, ids, order = prev["class_id"], prev["source_id"], prev["query_index"]
            original = prev["original"].astype(float)
            dense = prev["own"].astype(float)
        diagnostic = FOLDER/f"diagnose-{split}.json"
        info = check(diagnostic)
        assert info["label_diagnostic"] and info["queries"] == n
        print(split)
        with np.load(diagnostic.with_suffix(".npz")) as data:
            np.testing.assert_array_equal(labs, data["class_id"])
            np.testing.assert_array_equal(ids, data["source_id"])
            np.testing.assert_array_equal(order, data["query_index"])
            for name, result in info["results"].items():
                hist = data[name]
                assert hist.shape == (len(info["classes"]), 3, N+1) and hist.min() >= 0
                assert hist.sum() == n*m
                np.testing.assert_array_equal(hist.sum((1, 2)), m*np.bincount(labs))
                for j in range(len(hist)):
                    np.testing.assert_array_equal(np.bincount(data[name+"_source"][labs == j], minlength=N+1),
                                                  hist[j, 0])
                total = hist.sum(0)
                np.testing.assert_array_equal(total.sum(1), result["total"])
                p = total/total.sum(1, keepdims=True)
                np.testing.assert_allclose(p[:, 0], result["first"])
                np.testing.assert_allclose(p[:, :40].sum(1), result["percentile01"])
                np.testing.assert_array_equal([np.searchsorted(v.cumsum(), .5) for v in p], result["median"])
                print(name, total[:, 0], "enrichment", np.round(p[:, 0]*(N+1), 3))
        for phase in ("pilot", "sparse"):
            path = FOLDER/f"{phase}-{split}.json"
            meta = check(path)
            assert meta["b1_error"] < 2e-6 and meta["replay"] < 1e-4
            with np.load(path.with_suffix(".npz")) as data:
                ix = data["query_index"]
                assert len(ix) == meta["queries"] and (np.diff(ix)>0).all()
                np.testing.assert_array_equal(ids[ix], data["source_id"])
                np.testing.assert_array_equal(labs[ix], data["class_id"])
                for name, record in meta["results"].items():
                    metrics(data[name], record, len(ix))
                if phase == "pilot":
                    assert meta["diagnostic"] == sha(diagnostic) and meta["primary"] == "conditional"
                    assert (np.bincount(labs[ix]) == 32).all()
                    assert abs(meta["sizes"][-1]-(601+N)) < 1e-3
                    np.testing.assert_allclose(data["local"][:, 0], original[ix, 0], atol=5e-4, rtol=0)
                    for name in ("local", "wrong_word", "wrong_grid"):
                        change = data["conditional"][:, 0] - data[name][:, 0]
                        print("Conditional pilot AP vs", name, ci(change, labs[ix]))
                    continue
                expected = meta["decision"]
                np.testing.assert_array_equal(ix, order)
                assert expected["pilot"] == [sha(f) for f in pilots] and expected["primary"] == meta["primary"] == "bank"
                for key, val in expected["levels"].items():
                    np.testing.assert_allclose(val, np.mean([s[key]["metrics"] for s in scores], axis=0))
                assert max((k for k in scores[0] if k != "local"), key=lambda k: tuple(expected["levels"][k])) == "bank"
                a, b, c, d = data["arms"].astype(float).T
                np.testing.assert_allclose(a.mean(), original[:, 0].mean(), atol=1e-6, rtol=0)
                np.testing.assert_allclose(d, data["bank"][:, 0], atol=1e-6, rtol=0)
                source, rest = (b-a+d-c)/2, (c-a+d-b)/2
                out = meta["rank_attribution"]
                np.testing.assert_allclose([out[k] for k in ("original","after","source","rest")],
                                           100*np.array([a.mean(),d.mean(),source.mean(),rest.mean()]), atol=1e-9)
                print("rank source and rest", ci(source, labs), ci(rest, labs))
                for key, other in (("base", original), ("dense", dense), ("null_grid", data["null_grid"]), ("cka", data["cka"])):
                    val = data["bank"]
                    before = a if key == "base" else other[:, 0]
                    print("sparse vs", key, "AP", ci(d-before, labs),
                          "all10", ci((val[:, 3]<11).astype(float) - (other[:, 3]<11), labs),
                          "all1", ci((val[:, 3]==1).astype(float) - (other[:, 3]==1), labs))


if __name__ == "__main__":
    audit()
