"""Verify the AP and lexical decompositions against the independent null run."""

import numpy as np

from experiments.word_disagreement.verify_null import ROOT, DIR, SPLITS, read, sha, effect, KEYS

COLUMNS = ("interior", "enter_exit", "denominator", "delta", "fixed_denominator",
           "gain", "loss", "positives", "top_pos", "top_neg", "head_log", "all_log",
           "both_flip", "original_ap", "updated_ap")


def check(s):
    f = DIR/f"rank-pilot-{s}.json"
    previous = DIR/f"null-pilot-{s}.json"
    m, ref = read(f), read(previous)
    assert m["commit"] == "5fc3e0968fe8087f27d98175489375f0e7b2ce26" and m["keys"] == list(KEYS)
    assert m["error"] < 1e-6 and tuple(m["columns"]) == COLUMNS
    for path in (f, previous):
        assert sha(path.with_suffix(".npz")) == read(path)["npz_sha256"]
    for k in ("split", "classes", "queries", "photos", "seed", "anchors", "branch",
              "bank", "device", "coverage", "panel", "phase"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(f.with_suffix(".npz")) as a, np.load(previous.with_suffix(".npz")) as b:
        for key in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[key], b[key])
        q = a["class_id"]
        print(s, "evaluator error", m["error"])
        for j, key in enumerate(KEYS):
            z = a[key]
            assert z.shape == (len(q), len(COLUMNS)) and np.isfinite(z).all()
            np.testing.assert_allclose(z.mean(0), m["results"][key], atol=1e-10)
            np.testing.assert_allclose(z[:, :3].sum(1), z[:, 3], atol=1e-10)
            np.testing.assert_allclose(z[:, 5:7].sum(1), z[:, 0], atol=1e-10)
            np.testing.assert_allclose(z[:, 14]-z[:, 13], z[:, 3], atol=1e-10)
            np.testing.assert_allclose(z[:, 8]-z[:, 9], z[:, 10], atol=1e-10)
            assert (z[:, 5]>=0).all() and (z[:, 6]<=0).all()
            if s == "sketchy_1":
                np.testing.assert_allclose(z[:, (1, 2, 7)], 0, atol=1e-10)
                np.testing.assert_allclose(z[:, 3], z[:, 4], atol=1e-10)
            else:
                n = (b[key][:, 1]*200).round()-(b["original"][:, 1]*200).round()
                np.testing.assert_array_equal(z[:, 7], n)
            for u, v in ((z[:, 11], b["diagnostics"][:, j, 2]),
                         (z[:, 14], b[key][:, 0]), (z[:, 13], b["original"][:, 0])):
                assert abs(u-v).mean() < 1e-5 and abs(u-v).max() < .010001
            if j:
                print(s, key, "AP terms, net, fixed, gain, loss", np.round(100*z[:, :7].mean(0), 6))
                print(s, key, "pos, neg, head, all", np.round(100*z[:, 8:12].mean(0), 6),
                      "count change", z[:, 7].mean(), "crossed zero", int(z[:, 12].sum()))
                for col in (0, 3, 4, 10):
                    print(s, key, COLUMNS[col], effect(z[:, col], q))
                print(s, key, "head minus all", effect(z[:, 10]-z[:, 11], q))


if __name__ == "__main__":
    for split in SPLITS[:2]:
        check(split)
