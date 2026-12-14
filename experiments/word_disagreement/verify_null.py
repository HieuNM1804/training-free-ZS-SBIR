"""Separate the exact null from the text and visual terms using paired score replays."""

import numpy as np

from experiments.word_disagreement.verify import ROOT, DIR, SPLITS, read, sha, effect, summary

KEYS = ("original", "visual_only", "text_only", "together")


def check(s):
    f = DIR/f"null-pilot-{s}.json"
    pilot = DIR/f"contest-pilot-{s}.json"
    m, ref = read(f), read(pilot)
    assert m["commit"] == "21a52061b22eed7c5f669a329c70f27d428d8c41" and m["keys"] == list(KEYS)
    assert max(m["error"]) < 1e-8 and len(m["error"]) == 4
    for path in (f, pilot):
        assert sha(path.with_suffix(".npz")) == read(path)["npz_sha256"]
    for k in ("split", "classes", "queries", "photos", "seed", "anchors", "branch", "bank", "device",
              "coverage", "panel", "columns", "phase"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(f.with_suffix(".npz")) as a, np.load(pilot.with_suffix(".npz")) as b:
        for key in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[key], b[key])
        z, q, total = a["diagnostics"], a["class_id"], a["total"]
        assert z.shape == (len(q), 4, 5) and np.isfinite(z).all()
        assert (total>=0).all() and (total<=1+1e-8).all()
        np.testing.assert_allclose(z[:, 0], 0, atol=1e-8)
        np.testing.assert_allclose(z[:, :, 0], z[:, :, 1], atol=1e-8)
        np.testing.assert_allclose(z[:, :, 0], z[:, :, 3]+z[:, :, 4], atol=1e-8)
        np.testing.assert_allclose(z[:, 1, 0]+z[:, 2, 0], z[:, 3, 0], atol=1e-8)
        assert (abs(z[:, :, 0]) <= 2*total[:, None]+1e-8).all()
        rows = []
        print(s, "errors", m["error"], "mean TV", total.mean())
        for j, tag in enumerate(KEYS):
            x, r = a[tag].astype(float), m["results"][tag]
            summary(x, r)
            np.testing.assert_allclose(x[:, 5].mean(), r["win"])
            print(s, tag, "AP, misses, source, win", np.round(
                [r["ap_p"][0], r["misses"], r["source"], 100*r["win"]], 5))
            rows.append(x)
            if j in (0, 3):
                before = b["original" if not j else "discord"]
                assert abs(x[:, :2]-before[:, :2]).mean() < 5e-6
                np.testing.assert_array_equal(x[:, 1]==0, before[:, 1]==0)
            else:
                print(s, tag, "relative, log", effect(z[:, j, 0], q), effect(z[:, j, 2], q))
        print(s, "together relative, log", effect(z[:, 3, 0], q), effect(z[:, 3, 2], q))
        base, visual, text, together = rows
        v = (visual-base+together-text)/2
        t = (text-base+together-visual)/2
        np.testing.assert_allclose(v+t, together-base, atol=1e-10)
        for label, delta in (("visual", v), ("negative_text", t), ("interaction", together-visual-text+base),
                             ("vs_null", together-text), ("vs_shuffle", together-b["shuffle"])):
            print(s, label, "AP", effect(delta[:, 0], q), "win", effect(delta[:, 5], q))


if __name__ == "__main__":
    for split in SPLITS[:2]:
        check(split)
