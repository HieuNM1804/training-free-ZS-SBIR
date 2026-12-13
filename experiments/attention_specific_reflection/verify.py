"""Verify locked study evidence independently of the Kaggle runtime."""

import numpy as np

from experiments.layernorm_fiber.verify import PROTOCOL, ROOT, RESULTS, SPLITS, read, sha, paired


STUDY = ROOT / "docs/results/attention-specific-reflection"
FOLDER = STUDY / "results"
COMMIT = "bb7b8f8ac2c9be7e09a8ffe262f80960ed2d2ef7"
LOCK = "ff1bd02b852925d2b4487be2899e95d07a53b3b5203e8466b76b497377516c5e"


def file(stem, split):
    return FOLDER / f"{stem}-{split}.json"


def check():
    lock = FOLDER / "consensus-lock.json"
    assert sha(lock) == LOCK
    frozen = read(lock)
    assert frozen["primary"] == "consensus/oas"
    assert frozen["inputs"] == [sha(file("consensus", split)) for split in SPLITS[:2]]
    assert frozen["selection"]["inputs"] == [sha(file("shrinkage", split)) for split in SPLITS[:2]]
    assert frozen["previous_tu_observed"]
    inputs = STUDY / "contrasts"
    ref = read(inputs / "anchors.json")
    assert ref["bank"] == frozen["bank"] and ref["rows"] == 4096 and ref["replay_error"] < 1e-4
    captures = [read(inputs / f"{ds}-{j}.json") for ds in ("sketchy", "tuberlin") for j in [0, 1]]
    assert sum(r["rows"] for r in captures) == 81481 and max(r["error"] for r in captures) < 1e-4
    assert all(r["signature"] == ref["signature"][0] for r in captures)
    for rel, val in frozen["sources"].items():
        assert sha(ROOT / rel) == val, rel
    for split, (n, m) in PROTOCOL.items():
        prior = RESULTS / f"reflection-{split}.json"
        base = read(prior)
        assert sha(prior.with_suffix(".npz")) == base["npz_sha256"]
        studies = ["consensus"]
        if split != "tuberlin":
            studies.extend(["contrast-full", "contrast-pilot", "contrast-visual", "shrinkage"])
        for name in studies:
            path = file(name, split)
            r = read(path)
            assert r["split"] == split and r["photos"] == m and r["coverage"] == base["coverage"]
            assert r["bank"] == frozen["bank"] and r["seed"] == 42 and r["anchors"] == 4096
            for rel, val in r["sources"].items():
                assert sha(ROOT / rel) == val, rel
            assert sha(path.with_suffix(".npz")) == r["npz_sha256"]
            with np.load(path.with_suffix(".npz")) as tab, np.load(prior.with_suffix(".npz")) as old:
                ids = tab["query_index"]
                labels = tab["class_id"]
                assert len(ids) == r["queries"] and np.all(np.diff(ids) > 0)
                np.testing.assert_array_equal(labels, old["class_id"][ids])
                if r["phase"] == "full":
                    np.testing.assert_array_equal(ids, np.arange(n))
                    np.testing.assert_array_equal(tab["control"], old["exchange/full"])
                else:
                    assert ids[0] >= 0 and ids[-1] < n
                    np.testing.assert_array_equal(np.bincount(labels), np.full(len(r["classes"]), 32))
                for k, value in r["scores"].items():
                    assert tab[k].shape == (len(ids), 2) and np.isfinite(tab[k]).all()
                    np.testing.assert_allclose(tab[k].mean(0, dtype=float) * 100, value, atol=1e-7, rtol=0)
                if name == "contrast-full":
                    for key, (effect, ci) in r["paired"].items():
                        a, b = key.split(" minus ")
                        rec = paired(100 * (tab[a][:, 0].astype(float) - tab[b][:, 0]), labels)
                        np.testing.assert_allclose(rec["mean"], effect, atol=1e-8, rtol=0)
                        np.testing.assert_allclose(rec["class_ci"], ci, atol=1e-8, rtol=0)
                if name == "consensus":
                    assert r["sources"] == frozen["sources"] and frozen["selection"] == r["selection"]
                    assert r["primary"] == frozen["primary"] and r["canonical"] == [r["primary"], "control"]
                    if split == "tuberlin":
                        assert r["commit"] == COMMIT and r["lock"] == LOCK
                        assert set(r["scores"]) == {"control", r["primary"]}
                    for k, ci in r["paired_ci"].items():
                        delta = (tab[r["primary"]][:, 0].astype(float) - tab[k][:, 0]) * 100
                        effects = paired(delta, labels)
                        np.testing.assert_allclose(effects["class_ci"], ci, atol=1e-8, rtol=0)
                        if k == "control":
                            print(split, r["scores"][r["primary"]], effects)
    for stem, selection in (("shrinkage", frozen["selection"]["means"]), ("consensus", frozen["means"])):
        for k, expected in selection.items():
            vals = [read(file(stem, s))["scores"][k] for s in SPLITS[:2]]
            np.testing.assert_allclose(np.mean(vals, axis=0), expected, rtol=0, atol=1e-8)
        assert max(selection, key=lambda k: tuple(selection[k])) == frozen["primary"]
    print("Verified 11 experiments and three full replays of the locked control.")


if __name__ == "__main__":
    check()
