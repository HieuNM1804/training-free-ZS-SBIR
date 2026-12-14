"""Check the all-pairs partition. Resample classes only for within-class comparisons."""

import numpy as np

from experiments.cls_redistribution_control.verify import DIR as OLD, ROOT, SPLITS, read, sha

DIR = ROOT / "docs/results/cls-ranking-mechanism/results"
TAGS = ("cls_original", "cls_redistributed", "cls_static", "patch_redistributed", "patch_static")
EDGES = ((0, 1), (1, 2), (2, 4), (3, 4), (0, 4))
COUNTS = {"sketchy_1": [8029420, 192928738], "sketchy_2": [7693378, 153362588]}


def comparison(values, weights, groups):
    """Ratio of sums. Keep all partners and both orientations when resampling a class."""
    numerator, denominator = values
    agg = np.stack([np.bincount(groups, weights=x*weights) for x in (numerator, denominator)], axis=1)
    rng = np.random.default_rng(42)
    ids = rng.integers(len(agg), size=(5000, len(agg)))
    num, den = np.vstack((agg.sum(0), agg[ids].sum(1))).T
    assert (den > 0).all()
    pct = 100*num/den
    return np.round([pct[0], *np.quantile(pct[1:], [.025, .975])], 4)


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-10)


def check(split):
    p = DIR / f"pairs-{split}.json"
    m, ref = read(p), read(OLD / f"ar-{split}.json")
    assert (m["commit"], m["branch"]) == ("4cc88178f7e77b4a55d9df2fe76a3128671ec171",
                                         "research/cls-ranking-mechanism")
    assert m["npz_sha256"] == sha(p.with_suffix(".npz")) and m["anchors"] == 0
    assert m["replay"] < 1e-4 and m["error"] < 1e-5 and m["device"] == "Tesla T4" and m["seed"] == 42
    for key in ("split", "classes", "queries", "photos", "coverage"):
        assert m[key] == ref[key]
    for key, h in m["sources"].items():
        assert h == (ref["sources"][key] if key == "checkpoint" else sha(ROOT / key)), key
    assert m["edges"] == [[TAGS[i], TAGS[j]] for i, j in EDGES]
    assert len(m["columns"]) == 10 and len(m["cross"]) == 14
    with np.load(p.with_suffix(".npz")) as a, np.load(OLD / f"ar-{split}.npz") as b:
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], b[k])
        group, src, counts = a["class_id"], a["source_id"], a["counts"]
        pairs = np.stack((src, group), axis=1)
        assert len(np.unique(src)) == len(np.unique(pairs, axis=0))
        nclass = np.bincount(group)[group]
        np.testing.assert_array_equal(counts[:, 0], nclass - np.bincount(src)[src])
        np.testing.assert_array_equal(counts[:, 1], len(group) - nclass)
        assert (counts > 0).all() and counts.sum(0).tolist() == COUNTS[split] == m["counts"]
        results = {}
        for k, mean in m["means"].items():
            data = a[k]
            keys = m["columns"] if k in TAGS else m["cross"]
            assert data.shape == (len(group), 2, len(keys)) and np.isfinite(data).all()
            equal((data*counts[:, :, None]).sum(0)/counts.sum(0)[:, None], mean)
            prob = data[:, :, :6] if k in TAGS else data
            assert prob.min() >= 0 and prob.max() <= 1
            results[k] = dict(zip(keys, data.transpose(2, 0, 1), strict=True))
        for k in TAGS:
            z = results[k]
            equal(z["both"]+z["collide"]+z["reverse"], 1)
            equal((counts*(z["both"]+.5*z["collide"]-z["one"])).sum(0)/counts.sum(0), 0)
            equal(z["assignment"], z["both"]+z["valid_but_collide"])
            assert (z["margin_sq"]+1e-12 >= z["margin"]**2).all()
            assert (z["bias_sq"]+1e-12 >= z["abs_bias"]**2).all()
            energies = m["energies"][k]
            parts = np.array([energies[x] for x in ("common", "class", "source", "redraw")])
            equal(parts.sum(), energies["total"])
            print(split, k, "energy %", np.round(100*parts/parts.sum(), 4),
                  "within/between %", np.round(100*np.array(m["means"][k])[:, :6], 4))
        for x, y in m["edges"]:
            k = x+"__"+y
            z, old, new = results[k], results[x], results[y]
            equal(old["both"], z["old_both"])
            equal(new["both"], z["new_both"])
            equal(new["both"]-old["both"], z["gain"]-z["loss"])
            equal(z["gain"], z["from_collision"]+z["from_reverse"])
            equal(z["from_collision"], z["from_positive_collision"]+z["from_negative_collision"])
            equal(new["assignment"]-old["assignment"], z["assignment_gain"]-z["assignment_loss"])
            assert (z["to_positive_collision"] <= z["new_collision"]+1e-12).all()
            assert (z["new_collision"] <= z["loss"]+1e-12).all()
            dm = ((z["new_margin"]-z["old_both"])+(z["new_both"]-z["new_bias"]))/2
            dd = ((z["new_bias"]-z["old_both"])+(z["new_both"]-z["new_margin"]))/2
            equal(dm+dd, z["gain"]-z["loss"])
            stats = {"both": (z["gain"]-z["loss"], np.ones_like(dm)),
                     "assignment": (z["assignment_gain"]-z["assignment_loss"], np.ones_like(dm)),
                     "gross_gain": (z["gain"], np.ones_like(dm)),
                     "gross_loss": (z["loss"], np.ones_like(dm)),
                     "prior_positive_of_failure": (old["valid_but_collide"], 1-old["both"]),
                     "success_if_positive": (z["from_positive_collision"], old["valid_but_collide"]),
                     "success_if_other": (z["gain"]-z["from_positive_collision"],
                                          1-old["both"]-old["valid_but_collide"]),
                     "prior_positive_of_gain": (z["from_positive_collision"], z["gain"]),
                     "prior_collision_of_gain": (z["from_collision"], z["gain"]),
                     "net_positive_collision": (z["from_positive_collision"]-z["to_positive_collision"],
                                                np.ones_like(dm)),
                     "margin": (dm, np.ones_like(dm)), "preference": (dd, np.ones_like(dm))}
            for label, (num, den) in stats.items():
                ci = comparison((num[:, 0], den[:, 0]), counts[:, 0], group)
                across = counts[:, 1] @ num[:, 1] / (counts[:, 1] @ den[:, 1])
                print(split, k, label, ci, "across", round(100*across, 4))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
