"""Audit the structured patch comparisons without an image cache or a GPU."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, paired, read, sha


FOLDER = ROOT / "docs/results/patch-relation-geometry/results"
DOMAIN = ROOT / "docs/results/paired-domain-geometry/results"
OLD = ROOT / "docs/results/local-lexical-agreement/results"


def metadata(file):
    info = read(file)
    assert info["device"] == "Tesla T4" and info["branch"] == "research/patch-relation-geometry"
    assert re.fullmatch("[0-9a-f]{40}", info["commit"])
    for rel, val in info["sources"].items():
        if rel == "checkpoint":
            assert val == "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
        else:
            assert sha(ROOT / rel) == val, rel
    if "split" in info:
        split = info["split"]
        assert (info["queries"], info["photos"]) == PROTOCOL[split]
        assert sha(file.with_suffix(".npz")) == info["npz_sha256"]
        reference = read(DOMAIN / f"geometry-{split}.json")
        assert info["coverage"] == reference["coverage"] and info["bank"] == reference["bank"]
        assert info["classes"] == reference["classes"]
    return info


def effect(dif, classes):
    r = paired(100*np.asarray(dif, dtype=float), classes)
    return np.round([r["mean"], *r["class_ci"]], 4)


def diagnostic(split):
    path = FOLDER/f"structure-{split}.json"
    info = metadata(path)
    assert info["block"] == 8 and info["label_diagnostic"]
    with np.load(path.with_suffix(".npz")) as z, np.load(DOMAIN/f"geometry-{split}.npz") as old:
        for key in ("source_id", "class_id", "query_index"):
            np.testing.assert_array_equal(z[key], old[key])
        labels = z["class_id"]
        for j in range(2):
            np.testing.assert_array_equal(z["counts"][:, j], np.bincount(labels, weights=old["counts"][:, j]))
        for name, entry in info["results"].items():
            r = entry["report"]
            shares = entry["shares"]
            np.testing.assert_allclose(sum(shares[k] for k in ("common", "class", "source", "redraw")), 1., atol=1e-8)
            np.testing.assert_allclose(z[name+"_single"].mean(0, dtype=float), [r["single"][k] for k in info["singles"]])
            assert (z[name+"_single"][:, 5] == 1).sum() == entry["top10"]
            for j, group in enumerate(("within", "across")):
                means = np.average(z[name+"_pairs"][:, j], axis=0, weights=z["counts"][:, j])
                np.testing.assert_allclose(means, [r[group][k] for k in info["pair_columns"]], atol=1e-8)
            good, bad, prev, past = z[name+"_flips"].sum(0)
            assert past == z["counts"][:, 0].sum()
            np.testing.assert_allclose([good/past, bad/past, prev/past, (prev+good-bad)/past],
                         [entry["rescues"], entry["losses"], entry["b1"], r["within"]["one_way"]])
            print(split, name, "top10 count and %", entry["top10"], round(entry["top10"]*100/len(labels), 4))
        for key in ("site", "null", "cka", "distance", "mean", "b1"):
            other = old["b1_single"] if key == "b1" else z[key+"_single"]
            print("joint minus", key, "source @10", effect(z["joint_single"][:, 5]-other[:, 5], labels),
                  "class top1", effect(z["joint_single"][:, 7]-other[:, 7], labels))


def trials(split):
    results = {}
    for tag in ("cross", "quotient"):
        path = FOLDER / f"{tag}-{split}.json"
        meta = metadata(path)
        assert meta["b1_error"] < 2e-6 and meta["replay"] < 1e-4
        assert meta["columns"] == ["own_win", "own_top1", "own_top10", "own_rank", "category_top1"]
        if tag == "quotient":
            assert meta["matching_error"] < 1e-4 and meta["primary"] == "quotient"
        with np.load(path.with_suffix(".npz")) as z, np.load(DOMAIN / f"geometry-{split}.npz") as old:
            for key in ("source_id", "class_id", "query_index"):
                np.testing.assert_array_equal(z[key], old[key])
            labels = z["class_id"]
            for key, v in meta["results"].items():
                score, single = z[key], z[key+"_single"]
                assert score.shape == (len(labels), 2) and (score >= 0).all() and (score <= 1).all()
                assert single.shape == (len(labels), 5) and np.isfinite(single).all()
                np.testing.assert_allclose(100*score.mean(0, dtype=float), v["metrics"], atol=1e-8)
                np.testing.assert_allclose(single.mean(0, dtype=float), v["source"], atol=1e-8)
                assert int((score[:, 1] == 0).sum()) == v["misses"]
                assert key not in results
                results[key] = np.column_stack((score, single))
    with np.load(OLD / f"comparison-{split}.npz") as previous:
        np.testing.assert_array_equal(labels, previous["class_id"])
        np.testing.assert_allclose(results["local_original"][:, :2].mean(0, dtype=float),
                                   previous["agree_first_before"].mean(0, dtype=float), rtol=0., atol=2e-5)
    for key, row in results.items():
        baseline = "b1_original" if key.startswith("b1_") else "local_original"
        original = results[baseline]
        print(split, key, "mAP, source10, category1", np.round(row[:, [0, 4, 6]].mean(0, dtype=float)*100, 4),
              "misses", int((row[:, 1] == 0).sum()))
        for j, metric in ((0, "mAP"), (4, "source10")):
            print(metric, effect(row[:, j]-original[:, j], labels))
    for a, b in (("local_joint", "local_null"), ("local_joint", "local_cka"),
                 ("quotient", "null_quotient"), ("quotient", "full_site")):
        print(a, "vs", b, "mAP and source10",
              *[effect(results[a][:, k]-results[b][:, k], labels) for k in (0, 4)])
    return {k: 100*v[:, 0].mean(dtype=float) for k, v in results.items()}


def replay(split):
    earlier = FOLDER / f"cross-{split}.json"
    path = FOLDER / f"pixels-{split}.json"
    info = metadata(path)
    assert info["reference"] == sha(earlier)
    assert set(info["errors"]) == {"sketch", "photo"} and max(info["errors"].values()) < 5e-4
    with np.load(earlier.with_suffix(".npz")) as b, np.load(path.with_suffix(".npz")) as a:
        for k in ("class_id", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        vals = a["scores"].astype(float)
        diff = vals - b["local_joint"]
        assert vals.shape == (len(a["class_id"]), 2) and (vals >= 0).all() and (vals <= 1).all()
        np.testing.assert_allclose(info["metrics"], vals.mean(0)*100)
        np.testing.assert_allclose(info["change"], diff.mean(0)*100)
        np.testing.assert_allclose(info["maximum"], np.abs(diff).max(0))
        assert np.abs(diff.mean(0)).max() < 1e-5
        assert info["within_flips"] == np.count_nonzero((a["within"] < 11) != (b["local_joint_single"][:, 3] < 11))
        print(split, "pixels", info["metrics"], info["change"], info["within_flips"])


def redraw(split):
    prior = FOLDER / f"cross-{split}.json"
    path = FOLDER / f"margins-{split}.json"
    info = metadata(path)
    assert info["reference"] == sha(prior) and info["label_diagnostic"] and info["repeat"] == 0
    with np.load(prior.with_suffix(".npz")) as old, np.load(path.with_suffix(".npz")) as x:
        for k in ("class_id", "source_id", "query_index"):
            np.testing.assert_array_equal(old[k], x[k])
        cls, src, ix = x["class_id"], x["source_id"], x["query_index"]
        repeatable = np.bincount(src)[src] > 1
        for key, record in info["results"].items():
            if key in ("original", "own"):
                earlier = "local_joint" if key == "own" else "local_original"
                np.testing.assert_allclose(x[key][:, :2], old[earlier], rtol=0, atol=1e-6)
                np.testing.assert_array_equal(x[key][:, 2], old[earlier+"_single"][:, 3])
            else:
                mapped = x[key+"_perm"]
                np.testing.assert_array_equal(np.sort(mapped), ix)
                np.testing.assert_array_equal(ix != mapped, repeatable)
                np.testing.assert_array_equal(cls != cls[mapped], repeatable & (key == "other_class"))
                np.testing.assert_array_equal(src != src[mapped], repeatable & (key != "instance"))
            a = x[key].astype(float)
            assert a.shape == (len(src), 8) and np.isfinite(a).all()
            assert (a[:, 2] <= a[:, 3]).all() and (a[:, 7] <= a[:, 0]+1e-6).all()
            np.testing.assert_allclose(record["metrics"], a.mean(0))
            assert record["within10"] == int((a[:, 2] < 11).sum()) and record["all10"] == int((a[:, 3] < 11).sum())
            print(split, key, "AP, class-only AP term, source term, within10, all10, all1",
                  np.round([100*a[:, 0].mean(), 100*(a[:, 0]-a[:, 7]).mean(), 100*a[:, 7].mean(),
                            100*(a[:, 2]<11).mean(), 100*(a[:, 3]<11).mean(), 100*(a[:, 3]==1).mean()], 5))
        for left, right in (("own", "original"), ("instance", "own"), ("instance", "class")):
            a, b = x[left].astype(float), x[right].astype(float)
            print(left, "vs", right, "all10, AP, source contribution, other contributions",
                  effect((a[:, 3]<11).astype(float)-(b[:, 3]<11), cls), effect(a[:, 0]-b[:, 0], cls),
                  effect(a[:, 7]-b[:, 7], cls), effect((a[:, 0]-b[:, 0])-(a[:, 7]-b[:, 7]), cls))


def attribution(split):
    path = FOLDER / f"attribution-{split}.json"
    info = metadata(path)
    earlier = FOLDER / f"cross-{split}.json"
    assert info["reference"] == sha(earlier) and info["label_diagnostic"]
    assert info["k"] == (200 if split == "sketchy_2" else info["photos"])
    with np.load(path.with_suffix(".npz")) as z, np.load(earlier.with_suffix(".npz")) as base:
        for key in ("class_id", "source_id", "query_index"):
            np.testing.assert_array_equal(z[key], base[key])
        a, b, c, d = z["ap"].astype(float).T
        np.testing.assert_allclose(a, base["local_original"][:, 0], atol=1e-6, rtol=0)
        np.testing.assert_allclose(d, base["local_joint"][:, 0], atol=1e-6, rtol=0)
        s = .5*((b-a)+(d-c))
        r = .5*((c-a)+(d-b))
        np.testing.assert_allclose(s+r, d-a, atol=1e-12)
        np.testing.assert_allclose(info["results"]["arms"], z["ap"].mean(0, dtype=float)*100)
        np.testing.assert_allclose([s.mean()*100, r.mean()*100],
                                   [info["results"]["source"], info["results"]["rest"]], atol=1e-10)
        print("Source rank / rest of order AP", split, effect(s, z["class_id"]), effect(r, z["class_id"]))


def audit():
    workers = [metadata(FOLDER / f"capture-{i}.json") for i in range(2)]
    assert sum(x["rows"] for x in workers) == 52089
    assert all((x["block"], x["site"], x["lag"]) == (8, 49, 83) and x["max_error"] < 1e-4 for x in workers)
    both = []
    for split in SPLITS[:2]:
        diagnostic(split)
        both.append(trials(split))
        replay(split)
        redraw(split)
        attribution(split)
    mean = {k: np.mean([s[k] for s in both]) for k in both[0]}
    print("Transfer criterion", all(s["quotient"] >= 75 for s in both)
          and mean["quotient"] > max(mean["local_original"], mean["null_quotient"]))


if __name__ == "__main__":
    audit()
