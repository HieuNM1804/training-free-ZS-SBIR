"""Check discordance, intervention controls and score replay against independent runs."""

import numpy as np

from experiments.static_patch_read.verify import ROOT, DIR as OLD, SPLITS, read, sha, effect, summary

DIR = ROOT/"docs/results/word-disagreement/results"
KEYS = ("original", "discord", "reverse", "visual", "text_loss", "difference",
        "shuffle", "matched_visual", "matched_text_loss", "matched_shuffle")


def check(split, phase="pilot"):
    p, reference = DIR/f"contest-{phase}-{split}.json", OLD/f"full-{split}.json"
    m, baseline = read(p), read(reference)
    assert m["branch"] == "research/word-disagreement" and m["commit"] == "69a9b4d2e5573db8d1deff58681b658b67dc9766"
    assert max(m["error"]) < 1e-5 and tuple(m["keys"]) == KEYS
    for infile in (p, reference):
        assert sha(infile.with_suffix(".npz")) == read(infile)["npz_sha256"]
    for k in ("split", "classes", "queries", "photos", "columns", "coverage", "bank", "anchors", "device", "seed"):
        assert m[k] == baseline[k]
    for k, h in m["sources"].items():
        assert h == (baseline["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(p.with_suffix(".npz")) as a, np.load(reference.with_suffix(".npz")) as old:
        ids = np.flatnonzero(old["pilot"]) if phase == "pilot" else np.arange(m["queries"])
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], old[k][ids])
        assert len(ids) == m["panel"] and m["phase"] == phase
        q, z = a["class_id"], a["energy"]
        assert z.shape == (len(q), len(KEYS), 2) and np.isfinite(z).all()
        assert z.min() >= 0 and z.max() <= 1.00001
        assert z[:, 0].max() < 1e-5 and max(m["error"]) < 1e-8
        np.testing.assert_allclose(z[:, 1, 0], z[:, 2, 0], atol=1e-10)
        for k, row in zip(KEYS, z.mean(0, dtype=float), strict=True):
            print(split, k, "word TV, flip", np.round(row, 7))
        assert (z[:, 7:, 0] <= z[:, 1:2, 0]+1e-8).all()
        print(split, "match rate", np.mean(abs(z[:, 7:, 0]-z[:, 1:2, 0]) < 1e-8, axis=0))
        if phase == "pilot":
            previous = ROOT/f"docs/results/visual-word-choice/results/choice-pilot-{split}.npz"
            assert sha(previous) == read(previous.with_suffix(".json"))["npz_sha256"]
            with np.load(previous) as b:
                for key in ("word", "events", "needed", "query_index", "class_id", "source_id"):
                    np.testing.assert_array_equal(a[key], b[key])
                for key in ("original", "visual"):
                    assert abs(a[key][:, :2]-b[key][:, :2]).mean() < 1e-5
                    np.testing.assert_array_equal(a[key][:, 1]==0, b[key][:, 1]==0)
        f = ROOT/f"docs/results/single-word-fragility/results/deletions-{split}.npz"
        assert m["deletions"] == sha(f) == read(f.with_suffix(".json"))["npz_sha256"]
        with np.load(f) as audit:
            hit = audit["local_counts"][ids, 0] < read(f.with_suffix(".json"))["k"]
            flips = np.unpackbits(audit["local_bits"][ids], axis=1, count=601).astype(bool) != hit[:, None]
            row, word = np.nonzero(flips)
            for key, values in (("events", row), ("word", word), ("needed", hit[row])):
                np.testing.assert_array_equal(a[key], values)
        p, diff = a["lexical"].astype(float), a["change"]
        assert np.isfinite(diff).all() and (abs(diff)<=1-p+1e-6).all()
        for group in (True, False):
            indices = (hit[row] == group)
            print(split, "needed" if group else "harmful", "events, mean shift, fraction above 0",
                  sum(indices), diff[indices].mean(), (diff[indices]>0).mean())
        orig = a["original"]
        b = old["combined_static"][ids]
        err = abs(orig[:, :2]-b[:, :2])
        print(split, "replay", err.mean(0), err.max(0))
        assert err.mean(0).max() < 2e-5 and err.max() < .010001
        np.testing.assert_array_equal(orig[:, -2]<11, b[:, -2]<11)
        results = {}
        for k in KEYS:
            x, r = a[k].astype(float), m["results"][k]
            assert len(x) == len(ids)
            summary(x, r)
            np.testing.assert_allclose(x[:, 5].mean(), r["win"])
            results[k] = np.array([r["ap_p"][0], 100*r["win"], r["source"], r["misses"]])
            corrected = np.sum((orig[:, 1] == 0) & (x[:, 1]>0))
            broken = np.sum((orig[:, 1] > 0) & (x[:, 1]==0))
            assert corrected-broken == (orig[:, 1]==0).sum()-r["misses"]
            print(split, k, "AP,win,source,miss", np.round(results[k], 5), "corrected/broken", corrected, broken)
            if k != "discord":
                d = a["discord"]-x
                print(split, "discord minus", k, "AP", effect(d[:, 0], q), "win", effect(d[:, 5], q))
        return results


def advance(results):
    def avg(k):
        return np.mean([r[k] for r in results], axis=0)
    x = avg("discord")
    return (all(r["discord"][0]>75 for r in results) and x[3]<avg("original")[3] and x[1]>=avg("original")[1]
            and all(x[0]>avg(k)[0] for k in ("original", "reverse", "shuffle", "matched_text_loss", "matched_visual")))


if __name__ == "__main__":
    reports = [check(s) for s in SPLITS[:2]]
    print("advance", advance(reports))
