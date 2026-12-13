"""Compare signed AP interactions at equal per-query variance and covariance."""

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, RESULTS, SPLITS, PROTOCOL, read, sha, paired


FOLDER = ROOT / "docs/results/patch-competition-attribution/results"


def audit():
    for s in SPLITS[:2]:
        old = read(RESULTS / f"reflection-{s}.json")
        for stem in ("competition", "symmetric"):
            f = FOLDER / f"{stem}-{s}.json"
            r = read(f)
            assert r["seed"] == 42 and r["split"] == s and r["coverage"] == old["coverage"]
            assert r["bank"] == old["bank"] and PROTOCOL[s] == (r["queries"], r["photos"])
            for rel, v in r["sources"].items():
                assert sha(ROOT / rel) == v, rel
            assert r["npz_sha256"] == sha(f.with_suffix(".npz"))
            with np.load(f.with_suffix(".npz")) as data:
                np.testing.assert_array_equal(data["query_index"], np.arange(r["queries"]))
                for key, result in r["scores"].items():
                    np.testing.assert_allclose(100 * data[key].mean(0, dtype=float), result, atol=1e-7, rtol=0)
        assert r["reference"] == sha(FOLDER / f"competition-{s}.json")
        with np.load(f.with_suffix(".npz")) as y, np.load(FOLDER / f"competition-{s}.npz") as x:
            for key in ("control", "observed", "intrinsic", "dependence", "query_index", "class_id"):
                np.testing.assert_array_equal(x[key], y[key])
            flip = x["winner_control"] != x["winner_observed"]
            def diff(k):
                return np.diff(x["factor_" + k][flip].astype(float), axis=1)[:, 0]
            i, d, whole = (diff(k) for k in ("intrinsic", "dependence", "observed"))
            np.testing.assert_allclose(i + d, whole, atol=1e-6, rtol=0)
            print(s, "flips", int(flip.sum()), "selected correlation", np.corrcoef(i, d)[0, 1])
            gram = y["gram"].astype(float)
            v = gram[:, 0, 0] + gram[:, 1, 1]
            np.testing.assert_allclose(v + 2 * gram[:, 0, 1], gram[:, 2, 2], atol=1e-5, rtol=0)
            print("All queries, weighted variance cancelled", 1 - gram[:, 2, 2].sum() / v.sum())
            def effect(prefix):
                return 100 * (y[prefix + "observed"][:, 0].astype(float) + y["control"][:, 0]
                              - y[prefix + "intrinsic"][:, 0] - y[prefix + "dependence"][:, 0])
            pos, neg = effect(""), effect("negative/")
            for key, val in (("original", pos), ("reversed", neg), ("difference", pos - neg),
                             ("even", .5 * (pos + neg)), ("odd", .5 * (pos - neg))):
                print(key, paired(val, x["class_id"]))


if __name__ == "__main__":
    audit()
