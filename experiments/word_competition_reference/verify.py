"""Check the fixed-bank pilot and replay hard deletions against the previous full experiment."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, read, sha
from experiments.relation_origin.verify import effect
from experiments.single_word_fragility.verify import DIR as OLD

DIR = ROOT/"docs/results/word-competition-reference/results"
NAMES = ("pivotal", "reverse", "confirm", "frequency", "shuffled", "prior")


def check(s):
    path = DIR/f"competition-{s}.json"
    ref = OLD/f"deletions-{s}.npz"
    m = read(path)
    prev = read(ref.with_suffix(".json"))
    assert m["seed"] == 42 and m["device"] == "Tesla T4"
    assert m["branch"] == "research/word-competition-reference"
    assert re.fullmatch("[0-9a-f]{40}", m["commit"]) and m["anchors"] == 4096
    for k, h in m["sources"].items():
        assert h == (prev["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    assert m["diagnostic"] == sha(ref) and m["npz_sha256"] == sha(path.with_suffix(".npz"))
    assert (m["queries"], m["photos"]) == PROTOCOL[s]
    assert m["reference_error"] < 1e-4 and m["replay"] < 1e-4 and m["b1_error"] < 2e-6
    for k in ("split", "classes", "coverage", "bank"):
        assert m[k] == prev[k]
    rows = m["results"]
    with np.load(ref) as b, np.load(path.with_suffix(".npz")) as a:
        ids = a["query_index"]
        q = a["class_id"]
        np.testing.assert_array_equal(q, b["class_id"][ids])
        np.testing.assert_array_equal(a["source_id"], b["source_id"][ids])
        assert len(np.unique(ids)) == len(ids) == m["pilot"] and (np.bincount(q) == 32).all()
        for name in ("plain", "local"):
            old = a[name+"_original"]
            hit = a[name+"_hit"]
            outcomes = np.unpackbits(b[name+"_bits"][ids], axis=1, count=601).astype(bool)
            np.testing.assert_array_equal(hit, old[:, 1] > 0)
            np.testing.assert_array_equal(hit, b[name+"_counts"][ids, 0] < prev["k"])
            counts = {k: a[name+"_pairs_"+k] for k in ("pivotal", "reverse", "agree", "confirm", "frequency")}
            total = counts["frequency"]
            assert ((total <= 4096) & (total >= 0)).all()
            assert (counts["reverse"] + counts["agree"] <= total*(total-1)//2).all()
            for key in ("original", *NAMES):
                tag = name+"_"+key
                entry = rows[tag]
                score = a[tag]
                assert score.shape == (len(ids), 2) and ((score >= 0) & (score <= 1.000001)).all()
                np.testing.assert_allclose(100*score.mean(0, dtype=float), entry["ap_p"])
                assert (score[:, 1] == 0).sum() == entry["misses"]
                if key == "original":
                    continue
                mass, peak, change = a[tag+"_diag"].T
                assert ((mass <= 1 + 1e-12) & (mass >= peak - 1e-12) & (peak >= 0)).all()
                assert (np.abs(change) <= mass + 1e-12).all()
                if key in ("pivotal", "confirm"):
                    base = "reverse" if key == "pivotal" else "agree"
                    assert (counts[key] <= counts[base]).all()
                    np.testing.assert_allclose(mass, counts[key] / np.maximum(1, counts[base]))
                if key == "prior":
                    np.testing.assert_allclose(change, b[name+"_weighted"][ids] - hit, atol=1e-12)
                np.testing.assert_allclose(entry["soft"], [change[~hit].sum(), -change[hit].sum()])
                word = a[tag+"_word"]
                assert ((word >= -1) & (word < 601)).all() and ((word < 0) == (mass == 0)).all()
                result = np.where(word >= 0, outcomes[np.arange(len(ids)), word], hit)
                assert entry["hard"] == [(result & ~hit).sum(), (~result & hit).sum()]
                if key == "prior":
                    np.testing.assert_array_equal(word, b[name+"_word"][ids, 0])
                print(s, tag, "AP change", effect(score[:,0]-old[:,0], q),
                      "hard", entry["hard"], "mean mass", round(mass.mean(), 4))
    return rows


if __name__ == "__main__":
    info = [check(s) for s in SPLITS[:2]]
    scores = {k: np.mean([d["local_"+k]["ap_p"][0] for d in info]) for k in ("original", *NAMES)}
    keep = all(d["local_pivotal"]["misses"] <= d["local_original"]["misses"] for d in info)
    print("Advance", keep and scores["pivotal"] > max(v for k, v in scores.items() if k != "pivotal"))
