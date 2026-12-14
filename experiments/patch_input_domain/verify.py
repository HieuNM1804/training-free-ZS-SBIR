"""Validate first-block identities, class-level observations and retrieval interventions offline."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, paired, read, sha


FOLDER = ROOT / "docs/results/patch-input-domain/results"
DOMAIN = ROOT / "docs/results/paired-domain-geometry/results"


def check(path):
    info = read(path)
    assert info["branch"] == "research/patch-input-domain" and info["device"] == "Tesla T4"
    assert re.fullmatch("[0-9a-f]{40}", info["commit"])
    for key, value in info["sources"].items():
        assert value == (read(DOMAIN/"trace-worker-0.json")["sources"]["checkpoint"] if key=="checkpoint"
                         else sha(ROOT/key)), key
    if "split" in info:
        geo = read(DOMAIN / ("geometry-"+info["split"]+".json"))
        assert info["classes"] == geo["classes"] and info["coverage"] == geo["coverage"]
        assert info["bank"] == geo["bank"] and info["photos"] == geo["photos"]
        assert info["npz_sha256"] == sha(path.with_suffix(".npz"))
    return info


def interval(num, weights):
    rng = np.random.default_rng(42)
    idx = rng.integers(len(num), size=(5000, len(num)))
    boot = num[idx].sum(1)/weights[idx].sum(1)
    return np.r_[num.sum()/weights.sum(), np.quantile(boot, [.025, .975])]


def estimate(diff, labels):
    result = paired(np.asarray(diff, dtype=float), labels)
    return np.round([result["mean"], *result["class_ci"]], 5)


def correlation(x, y, labels):
    def center(a):
        return a - (np.bincount(labels, weights=a)/np.bincount(labels))[labels]
    u, v = center(x), center(y)
    num = np.bincount(labels, weights=u*v)
    a, b = np.bincount(labels, weights=u*u), np.bincount(labels, weights=v*v)
    pooled = num.sum()/np.sqrt(a.sum()*b.sum())
    return num/np.sqrt(a*b), pooled


def descriptive(split):
    file = FOLDER/f"input-{split}.json"
    m = check(file)
    assert m["label_diagnostic"] and (m["queries"], m["photos"]) == PROTOCOL[split]
    print(split, m["queries"], m["photos"])
    with np.load(file.with_suffix(".npz")) as a, np.load(DOMAIN/f"geometry-{split}.npz") as b:
        q, g, src = a["class_id"], a["gallery_class"], a["source_id"]
        np.testing.assert_array_equal(q, b["class_id"])
        np.testing.assert_array_equal(src, b["source_id"])
        np.testing.assert_array_equal(g[src], q)
        assert len(g) == m["photos"]
        for k, labels in (("sketch", q), ("source", q), ("gallery", g)):
            w = a[k+"_sizes"]
            np.testing.assert_array_equal(w, np.bincount(labels))
            stats, sensory = a[k+"_stats"], a[k+"_sensory"]
            assert stats.shape == (len(m["classes"]), 12, len(m["columns"]))
            np.testing.assert_allclose(sensory[:, -3:].sum(1), 1, atol=2e-6)
            np.testing.assert_allclose(stats[:, :, 1], stats[:, :, 3]-stats[:, :, 4]-stats[:, :, 2]+stats[:, :, 5:13].sum(2),
                                       rtol=0, atol=1e-5)
            for fields, cols in ((stats.mean(1), m["columns"]), (sensory, m["sensory"])):
                np.testing.assert_allclose(np.average(fields, weights=w, axis=0), [m["results"][k][j] for j in cols],
                                           rtol=0, atol=1e-9)
        w = a["sketch_sizes"]
        for entry, key in (("sensory", "constant_share"), ("sensory", "detail_norm"),
                           ("columns", "value_constant"), ("columns", "patch_mass"),
                           ("columns", "spread_detail"), ("columns","select_position")):
            index = m[entry].index(key)
            if entry == "sensory":
                delta = (a["sketch_sensory"]-a["source_sensory"])[:, index]
            else:
                delta = (a["sketch_stats"]-a["source_stats"])[:, :, index].mean(1)
            print(key, np.round(interval(w*delta, w), 5), int((delta>0).sum()))
        j = (m["sensory"]+m["columns"]).index("constant_share")
        native = a["native_corr"][:, j]
        for k in ("native", "patch", "b1"):
            r = a[k+"_corr"][:, j]
            print(k, "mean class r", np.round(interval(r,np.ones_like(r)),4),
                  "native - method", np.round(interval(native-r,np.ones_like(r)),4))
        return q, g, src, native, m["correlations"]


def validate(split, photo=True):
    q, g, src, native, ref = descriptive(split)
    for role in (("pilot", "photo") if photo else ("pilot",)):
        file = FOLDER/f"{role}-{split}.json"
        meta = check(file)
        assert meta["replay"] < 6e-5 and max(meta["errors"]) < 1e-4 and meta["seed"] == 42
        assert meta["queries"] == 32*len(meta["classes"])
        if role == "photo":
            assert meta["reference"] == sha(FOLDER/f"input-{split}.json")
        with np.load(file.with_suffix(".npz")) as a:
            idx, labs = a["query_index"], a["class_id"]
            assert (np.diff(idx)>0).all() and (np.bincount(labs)==32).all()
            np.testing.assert_array_equal(labs,q[idx])
            np.testing.assert_array_equal(src[idx],a["source_id"])
            for tag, out in meta["results"].items():
                x = a[tag]
                mode = tag.split("_")[0]
                base = mode+"_original"
                assert np.isfinite(x).all() and (x[:, :2] >= 0).all() and (x[:, :2] <= 1).all()
                np.testing.assert_allclose(x[:, :2].mean(0, dtype=float)*100, out["metrics"])
                if role == "pilot":
                    ranks = a[tag+"_ranks"]
                    np.testing.assert_allclose(np.average(a[tag+"_pairs"],weights=a["counts"], axis=0),
                        [out["within"][c] for c in meta["pair_columns"]], atol=1e-7)
                else:
                    ranks = x[:, 2:]
                    np.testing.assert_array_equal(g, a["gallery_class"])
                    r, pool = correlation(a["constant_share"],a[tag+"_response"],g)
                    np.testing.assert_allclose(r,a[tag+"_corr"],rtol=0, atol=1e-8)
                    np.testing.assert_allclose(pool,out["pooled"],rtol=0,atol=1e-8)
                    if tag == base:
                        actual = "native" if mode=="visual" else mode
                        np.testing.assert_allclose(ref[actual]["constant_share"],pool,atol=1e-9)
                        if mode == "visual":
                            np.testing.assert_allclose(native,r,atol=1e-8)
                np.testing.assert_allclose(ranks.mean(0, dtype=float),out["source"])
                print(role, tag, round(out["metrics"][0],4), estimate(100*(x[:, 0]-a[base][:, 0]), labs),
                      "gap", round(out["gap"], 4), "energy", round(out["preference"],4),
                      "r", round(out.get("pooled", 0.),4))


def allocation(split):
    file = FOLDER/f"allocation-{split}.json"
    info = check(file)
    assert info["reference"] == sha(FOLDER/f"input-{split}.json") and info["replay"] < 1e-4
    with np.load(file.with_suffix(".npz")) as a, np.load(FOLDER/f"input-{split}.npz") as b:
        for key in ("sketch", "source", "gallery"):
            weight = a[key+"_count"]
            np.testing.assert_array_equal(weight,b[key+"_sizes"])
            r = a[key]
            np.testing.assert_allclose(r[:, 0], b[key+"_sensory"][:, 7], rtol=0., atol=1e-5)
            np.testing.assert_allclose(r[:, 2], r[:, 3], rtol=0., atol=1e-10)
            np.testing.assert_allclose(r[:, 0], r[:, 2]+r[:, 4]+r[:, 5], rtol=0., atol=1e-10)
            assert (r[:, 9:11] >= 1-1e-7).all() and (r[:, 9:11] <= 49+1e-7).all()
            np.testing.assert_allclose(np.average(r,weights=weight,axis=0),
                                       [info["results"][key][k] for k in info["columns"]], rtol=0., atol=1e-8)
        w = a["sketch_count"]
        for j,name in enumerate(info["columns"]):
            delta = a["sketch"][:,j]-a["source"][:,j]
            print(split, name, np.round([info["results"][k][name] for k in ("sketch","source")],5),
                  np.round(interval(w*delta, w), 5), int((delta>0).sum()))


def audit():
    workers = [check(FOLDER/f"capture-{i}.json") for i in (0, 1)]
    assert sum(w["rows"] for w in workers) == 52089 and max(max(w["errors"]) for w in workers) < 2e-4
    for split in SPLITS[:2]:
        validate(split)
        allocation(split)


if __name__=="__main__":
    audit()
