"""Verify conditional moments, fixed identities, and the class-stratified changes."""

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, paired, read, sha


FOLDER = ROOT / "docs/results/photo-error-coupling/results"
LOCAL = ROOT / "docs/results/local-lexical-agreement/results"


def audit():
    for split in SPLITS[:2]:
        path = FOLDER / f"coupling-{split}.json"
        meta = read(path)
        reference = LOCAL / f"comparison-{split}.json"
        baseline = read(reference)
        n, m = PROTOCOL[split]
        assert meta["coverage"] == baseline["coverage"] and meta["classes"] == baseline["classes"]
        assert meta["seed"] == 42 and meta["bank"] == read(LOCAL / f"local-full-{split}.json")["bank"]
        assert meta["npz_sha256"] == sha(path.with_suffix(".npz"))
        assert baseline["npz_sha256"] == sha(reference.with_suffix(".npz"))
        for rel, val in meta["sources"].items():
            assert sha(ROOT / rel) == val, rel
        fact_path = FOLDER / f"factorial-{split}.json"
        fact = read(fact_path)
        for rel, val in fact["sources"].items():
            assert sha(ROOT / rel) == val, rel
        assert fact["npz_sha256"] == sha(fact_path.with_suffix(".npz"))
        assert fact["reference"] == sha(path) and fact["coverage"] == meta["coverage"]
        assert fact["bank"] == meta["bank"] and fact["label_diagnostic"] and fact["seed"] == 42
        k = meta["k"]
        assert k == (200 if split == "sketchy_2" else 100)
        law_path = FOLDER / f"law-{split}.json"
        law = read(law_path)
        for rel, val in law["sources"].items():
            assert sha(ROOT / rel) == val, rel
        assert law["npz_sha256"] == sha(law_path.with_suffix(".npz"))
        assert law["reference"] == sha(path) and law["coverage"] == meta["coverage"]
        assert law["k"] == fact["k"] == k and law["bank"] == meta["bank"] and law["label_diagnostic"]
        assert law["columns"] == ["negative_hit", "positive_hit", "negative_mean", "best_positive"]
        assert law["split"] == fact["split"] == meta["split"] == split
        with np.load(path.with_suffix(".npz")) as tab, np.load(reference.with_suffix(".npz")) as old:
            np.testing.assert_array_equal(tab["query_index"], np.arange(n))
            np.testing.assert_array_equal(tab["class_id"], old["class_id"])
            for case, label in (("plain", "raw-word-times-B1"), ("local", "agree_first_before")):
                actual, mean, var, lower, best = tab[case].T
                simulated = tab[case + "_sampled"]
                assert np.isfinite(tab[case]).all() and (var >= 0).all()
                assert (actual >= 0).all() and (actual <= m).all() and simulated.shape == (n, 16)
                assert (simulated >= 0).all() and (simulated <= m).all()
                d2 = np.maximum(k - mean, 0.) ** 2
                np.testing.assert_allclose(lower, d2 / np.maximum(d2 + var, 1e-30), rtol=0, atol=1e-8)
                failed = actual >= k
                hit = (simulated < k).mean(1)
                r = meta["results"][case]
                assert r["failed"] == int(failed.sum()) and r["guaranteed_95"] == int((lower[failed] >= .95).sum())
                np.testing.assert_allclose([hit[failed].sum(), (1 - hit[~failed]).sum(), (1 - hit).sum()],
                                           [r["recovered"], r["introduced"], r["zero_after"]])
                np.testing.assert_allclose([actual.mean(), mean.mean(), simulated.mean()], r["mean_outrank"])
                np.testing.assert_array_equal(failed, old[label][:, 1] == 0)
                print(split, case, "misses", int(failed.sum()))
                print("Excess false photos", paired(actual - mean, tab["class_id"]))
                print("Change in hit rate, pp", paired(100 * (hit - (~failed).astype(float)), tab["class_id"]))
                print("Fraction of original misses rescued", paired(100 * hit[failed], tab["class_id"][failed]))
                with np.load(fact_path.with_suffix(".npz")) as combos:
                    np.testing.assert_array_equal(tab["query_index"], combos["query_index"])
                    np.testing.assert_array_equal(tab["class_id"], combos["class_id"])
                    x = combos[case]
                    assert x.shape == (n, 16, 4)
                    np.testing.assert_array_equal(x[:, :, 0], np.repeat(actual[:, None], 16, 1))
                    np.testing.assert_array_equal(x[:, :, 1], simulated)
                    np.testing.assert_allclose(x.mean((0, 1)), fact["results"][case]["mean_errors"])
                    np.testing.assert_allclose((x >= k).sum(0).mean(0), fact["results"][case]["misses"])
                    prob = (x < k).mean(1)
                    for j, name in enumerate(fact["arms"][2:], 2):
                        effect = paired(100 * (prob[:, j] - prob[:, 0]), tab["class_id"])
                        print(name, "hit rate pp", effect)
                    interaction = 100 * (prob[:, 3] - prob[:, 1] - prob[:, 2] + prob[:, 0])
                    print("Interaction", paired(interaction, tab["class_id"]))
                with np.load(law_path.with_suffix(".npz")) as exact:
                    classes = tab["class_id"]
                    np.testing.assert_array_equal(tab["query_index"], exact["query_index"])
                    np.testing.assert_array_equal(classes, exact["class_id"])
                    neg, pos, estimated, threshold = exact[case].T
                    np.testing.assert_array_equal(best, threshold)
                    np.testing.assert_allclose(estimated, mean, rtol=0., atol=1e-8)
                    assert (neg >= lower - 1e-8).all()
                    for j, (name, p) in enumerate((("negative", neg), ("positive", pos)), 1):
                        assert p.shape == (n,) and (p >= 0).all() and (p <= 1+1e-10).all()
                        summary = law["results"][case][name]
                        np.testing.assert_allclose([p[failed].sum(), (1 - p[~failed]).sum(), (1 - p).sum()],
                            [summary["recovered"], summary["introduced"], summary["misses"]], atol=1e-8, rtol=0.)
                        assert int((p[failed] >= .95).sum()) == summary["recover_95"]
                        print("Exact", name, summary)
                        print("Hit rate pp", paired(100 * (p - prob[:, 0]), classes))
                        print("Recovered %", paired(100 * p[failed], classes[failed]))
                        print("Simulation minus exact pp", 100 * (prob[:, j] - p).mean())


if __name__ == "__main__":
    audit()
