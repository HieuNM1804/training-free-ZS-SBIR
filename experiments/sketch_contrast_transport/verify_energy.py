"""Recompute native-domain summaries and compare with the original pilot trajectories."""

import numpy as np

from experiments.sketch_contrast_transport.verify import ROOT, DIR, OLD, SPLITS, read, sha, effect


def check(s):
    f = DIR/f"energy-{s}.json"
    previous, pilot = OLD/f"full-{s}.json", DIR/f"single-pilot-{s}.json"
    m, orig = read(f), read(previous)
    assert m["commit"] == "2221beb585d30eeec99a40422ae6f46da05e1fd8"
    assert m["branch"] == "research/sketch-contrast-transport" and m["anchors"] == 0
    for name in ("queries", "photos", "classes", "coverage", "split", "seed", "device"):
        assert m[name] == orig[name]
    for k, h in m["sources"].items():
        assert h == (orig["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    for p in (f, previous, pilot):
        assert read(p)["npz_sha256"] == sha(p.with_suffix(".npz"))
    assert m["columns"] == ["input", "attention", "isolated", "after_attention", "mlp", "output", "permutation"]
    with np.load(f.with_suffix(".npz")) as a, np.load(previous.with_suffix(".npz")) as b, np.load(
            pilot.with_suffix(".npz")) as r:
        for k in ("class_id", "source_id", "query_index"):
            np.testing.assert_array_equal(a[k], b[k])
        q = a["class_id"]
        x, y = a["sketch"].astype(float), a["photo"].astype(float)
        source = y[a["source_id"]]
        for k, z, n in (("sketch", x, len(q)), ("photo", y, m["photos"])):
            assert np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1.00001
            assert z.shape == (n, 8, 7)
            np.testing.assert_array_equal(z[:, :-1, 5], z[:, 1:, 0])
            np.testing.assert_allclose(z.mean(0), m["results"][k])
        match = np.abs(x[r["query_index"]][:, :, [1, 6]]-r["ratio"])
        print(s, "replay absolute errors", match.mean(), match.max())
        assert match.mean() < 1e-5 and match.max() < .001
        for k, z in (("sketch", x), ("source", source), ("full gallery", y)):
            print(s, k, "means", np.round(100*z.mean((0, 1)), 4))
            print(s, k, "attention", np.round(100*z[:, :, 1].mean(0), 3))
            print(s, k, "isolated", np.round(100*z[:, :, 2].mean(0), 3))
        for first, second, key in ((x, source, "domain"), (x, 0*x, "sketch"), (source, 0*source, "source")):
            delta = first-second
            gap = delta[:, :, 1]
            adjusted = gap-delta[:, :, 2]
            print(s, key, "attention", effect(gap.mean(1), q),
                  "minus isolated", effect(adjusted.mean(1), q), "minus input", effect(
                      (gap-delta[:, :, 0]).mean(1), q))
            print(s, key, "adjusted layers", np.round(100*adjusted.mean(0), 3))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
