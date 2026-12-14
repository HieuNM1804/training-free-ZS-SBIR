"""Reconstruct class-block estimates, analytic identities and experiment provenance offline."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, paired, read, sha


FOLDER = ROOT / "docs/results/paired-domain-geometry/results"
ANCHORS = ROOT / "docs/results/layernorm-fiber/results-standard-rows/input-audit.json"
BASE = ROOT / "docs/results/local-lexical-agreement/results"
CHECKPOINT = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


def check(path):
    info = read(path)
    for rel, digest in info["sources"].items():
        assert digest == (CHECKPOINT if rel == "checkpoint" else sha(ROOT / rel)), rel
    assert info["device"] == "Tesla T4" and info["branch"] == "research/paired-domain-geometry"
    if "npz_sha256" in info:
        assert sha(path.with_suffix(".npz")) == info["npz_sha256"]
    if "commit" in info:
        assert re.fullmatch("[a-f0-9]{40}", info["commit"])
    if "bank" in info:
        assert info["bank"] == read(ANCHORS)["anchors"]["bank_sha256"]
    return info


def ratio(values, weights):
    # All within-class pairs from each class move together. Each ordered pair has one vote.
    draws = np.random.default_rng(42).integers(len(values), size=(5000, len(values)))
    boot = (values*weights)[draws].sum(1)/weights[draws].sum(1)
    return np.round(100*np.r_[np.average(values, weights=weights), np.quantile(boot, [.025, .975])], 4)


def counts(src, labels):
    _, ids, size = np.unique(src, return_inverse=True, return_counts=True)
    n = np.bincount(labels)[labels]
    assert all(np.unique(labels[ids == k]).size == 1 for k in range(len(size)))
    return np.stack((n-size[ids], len(src)-n), 1)


def trajectory(split):
    file = FOLDER / f"geometry-{split}.json"
    geo = check(file)
    ref = read(BASE / f"comparison-{split}.json")
    assert geo["classes"] == ref["classes"] and geo["coverage"] == ref["coverage"]
    n, m = PROTOCOL[split]
    assert geo["label_diagnostic"] and (geo["source_matched"], geo["queries"], geo["photos"]) == (n, n, m)
    assert len(geo["results"]) == 41 and geo["matched_photos"] == len(geo["classes"])*100
    with np.load(file.with_suffix(".npz")) as a, np.load(BASE / f"comparison-{split}.npz") as b:
        labels = a["class_id"]
        ids = a["source_id"]
        assert np.unique(ids).size == geo["matched_photos"] and ids.min() >= 0 and ids.max() < m
        np.testing.assert_array_equal(labels, b["class_id"])
        np.testing.assert_array_equal(a["query_index"], np.arange(n))
        size = counts(ids, labels)
        np.testing.assert_array_equal(size, a["counts"])
        np.testing.assert_array_equal(size.sum(0), geo["ordered_pairs"])
        for name, val in geo["results"].items():
            for group in ("within", "across"):
                r = val[group]
                np.testing.assert_allclose(r["own_both"]+r["same_choice"]+r["reverse_both"], 1., atol=1e-7)
                np.testing.assert_allclose(r["own_both"]+.5*r["same_choice"], r["one_way"], atol=1e-7)
                np.testing.assert_allclose(r["shifted_both"]+.5*r["shifted_same_choice"], r["shifted_one_way"], atol=1e-7)
                np.testing.assert_allclose(r["preference_sq"]+r["shift_sq"]-2*r["shift_times_preference"],
                                           r["remaining_sq"], atol=1e-8)
            if name+"_single" in a:
                single = a[name+"_single"]
                assert single.shape == (n, len(geo["singles"]))
                target = [val["single"][k] for k in geo["singles"]]
                np.testing.assert_allclose(single.mean(0, dtype=float), target, atol=1e-7)
                mat = a[name+"_pairs"]
                assert mat.shape == (n, 2, len(geo["paired_columns"]))
                for j, group in enumerate(("within", "across")):
                    target = [val[group][k] for k in geo["paired_columns"]]
                    np.testing.assert_allclose(np.average(mat[:, j], axis=0, weights=size[:, j]), target, atol=1e-7)
        print(split, n, m, geo["ordered_pairs"])
        for left, right in (("native", "ln_post"), ("b1", "native"), ("patch", "native")):
            for key in ("contrast_win", "same_choice", "own_both"):
                j = geo["paired_columns"].index(key)
                dif = a[left+"_pairs"][:, 0, j]-a[right+"_pairs"][:, 0, j]
                w = np.bincount(labels, weights=size[:, 0])
                d = np.bincount(labels, weights=size[:, 0]*dif)/w
                print(left, right, key, ratio(d, w))
    return geo, labels, ids


def redraw(split, geo, labels, ids):
    path = FOLDER / f"repeat-{split}.json"
    info = check(path)
    assert info["reference"] == sha(FOLDER/f"geometry-{split}.json")
    assert geo["coverage"] == info["coverage"] and info["label_diagnostic"]
    assert max(info["replay"], info["reconstruction"]) < 6e-5
    use = np.bincount(ids)[ids] >= 2
    assert int(use.sum()) == info["eligible"]
    with np.load(path.with_suffix(".npz")) as a:
        np.testing.assert_array_equal(a["eligible"], use)
        sizes = a["sizes"]
        c = counts(ids[use], labels[use])
        for j in range(2):
            np.testing.assert_array_equal(np.bincount(labels[use], weights=c[:, j]), sizes[:, j])
        for k, result in info["results"].items():
            z = a[k]
            np.testing.assert_allclose((z*sizes[..., None]).sum(0)/sizes.sum(0)[:, None], result, atol=1e-12)
            for r, t in ((1, 2), (3, 4)):
                np.testing.assert_allclose(z[..., r]-z[..., t], z[..., 5], atol=1e-12)
        total = a["total"]
        partials = sum(a[k] for k in info["names"])
        np.testing.assert_allclose(partials[..., :-1], total[..., :-1], rtol=0, atol=1e-6)
        for j, k in ((2, "contrast"), (4, "preference")):
            print("Redraw", k, ratio(total[:, 0, j]/total[:, 0, j-1], sizes[:, 0]*total[:, 0, j-1]))
            for group in ("mlp", "att"):
                subtotal = sum(a[key] for key in info["names"] if key.startswith(group))
                print("Contribution", group, k, ratio(subtotal[:, 0, j]/total[:, 0, j], sizes[:, 0]*total[:, 0, j]))


def interventions(split, geo, labels, ids):
    ref = FOLDER / "reference.json"
    reference = check(ref)
    assert reference["rows"] == 4096 and reference["maximum"] < 6e-5
    for tag in ("ablation", "probe", "anova"):
        file = FOLDER / f"{tag}-{split}.json"
        meta = check(file)
        assert meta["coverage"] == geo["coverage"] and meta["classes"] == geo["classes"]
        assert meta["reference"] == sha(ref) and meta["replay"] < 6e-5
        assert meta["photos"] == geo["photos"]
        with np.load(file.with_suffix(".npz")) as a:
            if tag == "anova":
                np.testing.assert_array_equal(a["source_id"], ids)
                np.testing.assert_array_equal(a["class_id"], labels)
                assert meta["label_diagnostic"]
                for name, result in meta["results"].items():
                    values = a[name]
                    assert len(values) == len(labels) and (values >= 0).all()
                    np.testing.assert_allclose(values.mean(0), list(result.values()), rtol=1e-10)
                    np.testing.assert_allclose(values[:, 0].sum(), values[:, 1:5].sum(), rtol=1e-10)
                    np.testing.assert_allclose(values[:, 1], values[0, 1], atol=1e-15)
                    print(name, "absolute, shares, class-exclusion explained", round(result["total"], 8),
                          np.round(100*values[:, 1:5].sum(0)/values[:, 0].sum(), 3),
                          round(100*(1-result["error_other_class"]/result["total"]), 3))
                continue
            idx = a["query_index"]
            assert len(idx) == meta["queries"] and (np.diff(idx)>0).all()
            np.testing.assert_array_equal(a["class_id"], labels[idx])
            if tag == "probe":
                assert meta["exploratory_only"] == ["mean_only", "residual_only"]
                assert (np.bincount(labels[idx]) == 32).all()
                for branch, record in meta["results"].items():
                    for name, vals in record["metrics"].items():
                        mat = a[branch+"_"+name]
                        assert mat.shape == (len(idx), 2) and (mat >= 0).all() and (mat <= 1).all()
                        np.testing.assert_allclose(mat.mean(0, dtype=float)*100, vals, atol=1e-9)
                    for name in ("photo_mlp", "mean_only", "residual_only"):
                        delta = 100*(a[branch+"_"+name][:, 0]-a[branch+"_base"][:, 0])
                        print("pilot", branch, name, paired(delta, labels[idx]))
                continue
            np.testing.assert_array_equal(idx, np.arange(len(labels)))
            assert len(meta["results"]) == 8
            weights = a["pair_sizes"]
            np.testing.assert_array_equal(weights.sum(0), geo["ordered_pairs"])
            for name, info in meta["results"].items():
                value = a[name]
                assert info["error"] < 1e-6 and (value >= 0).all() and (value <= 1).all()
                assert value.shape == (len(idx), 2)
                np.testing.assert_allclose(value.mean(0, dtype=float)*100, info["metrics"], atol=1e-9)
                report = info["report"]
                target = [report["single"][k] for k in meta["singles"]]
                np.testing.assert_allclose(a[name+"_single"].mean(0, dtype=float), target, atol=1e-8)
                for j, arm in enumerate(("within", "across")):
                    vals = [report[arm][k] for k in meta["pair_columns"]]
                    np.testing.assert_allclose(np.average(a[name+"_pairs"][:, j], axis=0, weights=weights[:, j]),
                                               vals, atol=1e-8)
                print(name, "mAP change", paired(100*(value[:, 0]-a["base"][:, 0]), labels))
                if name == "photo_mlp":
                    j = meta["singles"].index("own_top10")
                    diff = a[name+"_single"][:, j]-a["base_single"][:, j]
                    print("Source within 10", paired(100*diff, labels))
                    for key in ("same_choice", "contrast_win"):
                        j = meta["pair_columns"].index(key)
                        dif = a[name+"_pairs"][:, 0, j] - a["base_pairs"][:, 0, j]
                        print("Source", key, ratio(dif, weights[:, 0]))


def audit():
    workers = [check(FOLDER/f"trace-worker-{i}.json") for i in range(2)]
    assert all(x["chunks"] == [12, 115] and x["max_error"] < 6e-5 for x in workers)
    assert sum(w["rows"] for w in workers) == 52089
    for split in SPLITS[:2]:
        geo, labels, ids = trajectory(split)
        redraw(split, geo, labels, ids)
        interventions(split, geo, labels, ids)


if __name__ == "__main__":
    audit()
