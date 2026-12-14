"""Audit photo-only oracles without confusing pivotal-word selection with a deployable classifier."""

import numpy as np

from experiments.withheld_word_context.verify import DIR, ROOT, OLD, SPLITS, read, sha, bracket, differences, effect
from experiments.withheld_word_context.association import events

COLS = ("native", "without", "word_only", "word_geometry", "geometry", "native_margin",
        "without_margin", "word_margin", "word_geometry_margin", "geometry_margin",
        "log_mean_ratio", "word_ap", "word_precision", "word_geometry_ap", "word_geometry_precision",
        "word_source_log_ratio", "withheld", "log_compatibility", "log_background",
        "class_log_context_lift", "odds")


def check(s):
    path, old = DIR/f"replay-{s}.json", DIR/f"context-{s}.json"
    f = OLD/f"deletions-{s}.npz"
    m, ref = read(path), read(old)
    assert m["commit"] == "180e793a657d65aa815b58d0f5a4d541b51f4cf1" and m["names"] == list(COLS)
    assert sha(f) == m["deletions"] and m["k"] == read(f.with_suffix(".json"))["k"]
    for item in (path, old):
        assert sha(item.with_suffix(".npz")) == read(item)["npz_sha256"]
    for k in ("seed", "branch", "photos", "queries", "anchors", "bank", "device", "split", "classes", "coverage"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    with np.load(f) as a, np.load(path.with_suffix(".npz")) as b, np.load(old.with_suffix(".npz")) as c:
        i, w, y, one = events(a, m["k"])
        for k, x in (("word", w), ("needed", y), ("single", one), ("query_index", i),
                     ("source_id", a["source_id"][i]), ("class_id", a["class_id"][i])):
            np.testing.assert_array_equal(b[k], x)
            if k != "single":
                np.testing.assert_array_equal(b[k][one], c[k])
        z = b["measurements"]
        assert z.shape == (m["panel"], len(COLS)) and np.isfinite(z).all()
        assert (z[:, :5] >= 0).all() and (z[:, :5] % 1 == 0).all()
        np.testing.assert_allclose(z[:, 17]-z[:, 18], z[:, 16], atol=1e-8)
        np.testing.assert_array_equal(z[:, :5]<m["k"], z[:, 5:10]>=0)
        np.testing.assert_allclose(z[one, 16], c["diagnostics"][:, 0], atol=1e-4)
        np.testing.assert_allclose(z[one, 20], c["log_odds"], atol=1e-4)
        print(s, "replay mismatch", ((z[:, 0]<m["k"])!=y).sum(), ((z[:, 1]<m["k"])==y).sum())
        stable = ((z[:, 0]<m["k"])==y) & ((z[:, 1]<m["k"])!=y)
        print(s, "failed replay rows and ranks", i[~stable], z[~stable, :2])
        cls, group = b["class_id"], w*(1+int(b["class_id"].max()))+b["class_id"]
        for tag, codes in (("word", w), ("word_class", group)):
            for column in (7, 10, 16):
                right = ((z[:, column]>=0)==y)
                macro = np.mean([right[codes==key].mean() for key in np.unique(codes)])
                print(s, "macro", tag, COLS[column], macro)
        if s == "sketchy_2":
            first = DIR/f"boundary-{s}.json"
            previous = read(first)
            assert previous["commit"] == "54cf6a5081184d3bbfaec44c27c18c5e04b1f928"
            for key, dig in previous["sources"].items():
                assert dig == (ref["sources"][key] if key == "checkpoint" else sha(ROOT/key))
            assert sha(first.with_suffix(".npz")) == previous["npz_sha256"]
            with np.load(first.with_suffix(".npz")) as d:
                for key in b.files:
                    if key != "measurements":
                        np.testing.assert_array_equal(b[key], d[key])
                delta = np.abs(d["measurements"]-z)
                assert delta[:, :11].max() == delta[:, 15:].max() == 0.
                print(s, "early protocol max absolute differences in AP or P", delta[:, 11:15].max(0))
        for code in np.unique(group):
            data = z[group==code][:, [2, 7, 10, 11, 12]]
            assert np.ptp(data, axis=0).max() < 1e-8
        for label, keep in (("all", np.ones(len(y), bool)), ("single", one), ("reproduced", stable)):
            for key, col in (("word", 7), ("geometry_x_word", 8), ("geometry", 9),
                             ("enrichment", 10), ("source", 15), ("seen", 16), ("class_context", 19)):
                prediction = z[:, col]>=0
                positive = prediction[keep & y].mean()
                negative = (~prediction[keep & ~y]).mean()
                print(s, label, key, "needed, harmful, balanced, raw", np.round(
                    100*np.asarray([positive, negative, (positive+negative)/2, np.mean(prediction[keep]==y[keep])]), 4))
            cond = (z[:, 7]>=0) & (z[:, 8]<0)
            reverse = (z[:, 7]<0) & (z[:, 8]>=0)
            print(s, label, "changed with geometry", int((cond&keep).sum()), int((reverse&keep).sum()))
        for rev in (False, True):
            ids = bracket(w[one], y[one], c["log_odds"], rev)
            ii, j, k, _ = ids
            print(s, "pairs with at least one same class",
                  ((cls[one][ii]==cls[one][j]) | (cls[one][ii]==cls[one][k])).sum())
            d = differences(z[one], ids, rev)
            for col in (7, 8, 10, 16, 17, 18, 19):
                print(s, rev, COLS[col], effect(d[:, col], w[one][ii], 1))


if __name__ == "__main__":
    for split in SPLITS[:2]:
        check(split)
