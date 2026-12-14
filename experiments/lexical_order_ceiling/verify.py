"""Rebuild the AP and source-rank contributions of each multiplicative term."""

import numpy as np

from experiments.static_patch_read.verify import ROOT, DIR as OLD, SPLITS, read, sha, summary, effect
from experiments.reference_free_read.verify import DIR as CLEAN

DIR = ROOT/"docs/results/lexical-order-ceiling/results"


def check(s):
    f = DIR/f"cap-{s}.json"
    old, clean = OLD/f"full-{s}.json", CLEAN/f"clean-{s}.json"
    m, b = read(f), read(old)
    assert m["branch"] == "research/lexical-order-ceiling" and m["commit"] == "c8cb9ba35e1fc516d0ef913228f72f4121be2e04"
    assert m["npz_sha256"] == sha(f.with_suffix(".npz")) and max(m["error"]) < 1e-5
    for file in (old, clean):
        assert read(file)["npz_sha256"] == sha(file.with_suffix(".npz"))
    for key in ("split", "classes", "queries", "photos", "columns", "coverage", "bank", "anchors", "device", "seed"):
        assert m[key] == b[key]
    for k, h in m["sources"].items():
        assert h == (b["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(f.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as prior, np.load(
            clean.with_suffix(".npz")) as reference:
        q = a["class_id"]
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], prior[k])
            np.testing.assert_array_equal(a[k], reference[k])
        for tag, expected in (("native_base", reference["b1"]), ("native_original", reference["b1_overlap"]),
                              ("locked_original", prior["combined_static"])):
            error = np.abs(a[tag][:, :2]-expected[:, :2])
            print(s, "replay", tag, error.max(0), error.mean(0, dtype=float))
            assert error.mean(0, dtype=float).max() < 2e-5 and error.max() < .010001
            np.testing.assert_array_equal(a[tag][:, -2] < 11, expected[:, -2] < 11)
        assert len(m["results"]) == 12
        for key, meta in m["results"].items():
            z = a[key]
            assert len(z) == len(q)
            summary(z, meta)
            np.testing.assert_allclose(meta["win"], z[:, 5].mean(dtype=float))
            print(s, key, "AP", round(meta["ap_p"][0], 4), "win", round(meta["win"]*100, 4),
                  "source", meta["source"], "miss", meta["misses"])
        for role in ("native", "locked"):
            def values(key):
                z = a[role+"_"+key].astype(float)
                return np.stack((z[:, 0], z[:, 5], z[:, -2] < 11, z[:, 1] == 0), 1)
            x, y = values("base"), values("original")
            for k, other in (("capacity", "recos"), ("norm", "cosine")):
                u, v = values(k), values(other)
                first, second = ((u-x)+(y-v))/2, ((v-x)+(y-u))/2
                np.testing.assert_allclose(first+second, y-x, atol=1e-12)
                rescued = (y[:, 3] == 1) & (v[:, 3] == 0)
                broken = (y[:, 3] == 0) & (v[:, 3] == 1)
                print(s, role, k, "rescued", rescued.sum(), "broken", broken.sum(),
                      "interaction", effect((y+x-v-u)[:, 0], q))
                for code, col in enumerate(("AP", "win", "source", "miss")):
                    print(s, role, k, col, effect(first[:, code], q),
                          other, effect(second[:, code], q), "remove", effect((v-y)[:, code], q))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
