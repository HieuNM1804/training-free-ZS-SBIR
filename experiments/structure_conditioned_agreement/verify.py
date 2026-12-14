"""Check the two coupling designs, score identities, paired effects and advance criteria."""

import numpy as np

from experiments.static_patch_read.verify import ROOT, DIR as OLD, SPLITS, read, sha, effect, summary

DIR = ROOT/"docs/results/structure-conditioned-agreement/results"


def check(s, phase="pilot", post=False):
    f = DIR/f"{'post-' if post else ''}{phase}-{s}.json"
    old = OLD/f"full-{s}.json"
    m, b = read(f), read(old)
    assert m["branch"] == "research/structure-conditioned-agreement"
    assert m["commit"] == ("179ae938e59fb1b75e3f66bbcfe76481064435b7" if post else "7de04e2fda0238d8659f3b01c57ab5d5a0b910a2")
    assert m["npz_sha256"] == sha(f.with_suffix(".npz")) and max(m["error"]) < 1e-5
    assert b["npz_sha256"] == sha(old.with_suffix(".npz")) and m["phase"] == phase
    for k in ("split", "classes", "queries", "photos", "columns", "coverage", "bank", "anchors", "device", "seed"):
        assert m[k] == b[k]
    for k, h in m["sources"].items():
        assert h == (b["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(f.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as base:
        ids = np.flatnonzero(base["pilot"]) if phase == "pilot" else np.arange(m["queries"])
        assert len(ids) == m["panel"]
        for k in ("query_index", "source_id", "class_id"):
            np.testing.assert_array_equal(a[k], base[k][ids])
        q, z = a["class_id"], a["measurements"].astype(float)
        assert z.shape == (len(q), 6, 3) and np.isfinite(z).all()
        assert (z >= -1e-6).all() and (z <= 1.000001).all()
        err = np.abs(a["original"][:, :2]-base["combined_static"][ids, :2])
        assert err.mean(0).max() < 1e-5 and err.max() < .010001
        if post:
            assert (z[:, 2] <= z[:, 0]+1e-6).all() and (z[:, 0] <= z[:, 1]+1e-6).all()
            assert (z[:, 3] <= z[:, 5]+1e-6).all() and (z[:, 5] <= z[:, 4]+1e-6).all()
            if phase == "pilot":
                with np.load(DIR/f"pilot-{s}.npz") as original:
                    for k in ("original", "paired", "gaussian", "query_index", "class_id", "source_id"):
                        np.testing.assert_array_equal(a[k], original[k])
                    np.testing.assert_array_equal(z[:, [0, 3, 4]], original["measurements"][:, [0, 3, 5]])
                    h = original["measurements"][:, 4, 0]
                    np.testing.assert_allclose(z[:, 1, 0]*z[:, 4, 0], z[:, 0, 0]*h, atol=1e-7)
            else:
                with np.load(DIR/f"post-pilot-{s}.npz") as pilot:
                    idx = pilot["query_index"]
                    for tag in m["results"]:
                        observed = a[tag][idx]
                        delta = abs(observed[:, :2]-pilot[tag][:, :2])
                        assert delta.mean(0).max() < 2e-5 and delta.max() < .010001
                        np.testing.assert_array_equal(observed[:, -2] < 11, pilot[tag][:, -2] < 11)
                    outside = ~base["pilot"]
                    print(s, "complement", outside.sum(), "AP", effect(
                          a["posterior"][outside, 0]-a["original"][outside, 0], q[outside]),
                          "source", effect(1.*(a["posterior"][outside, -2]<11)
                                           -(a["original"][outside, -2]<11), q[outside]))
        else:
            assert (z[:, 3] <= z[:, 5]+1e-6).all() and (z[:, 5] <= z[:, 4]+1e-6).all()
            w, h, k = z[:, 3, 0], z[:, 4, 0], z[:, 0, 0]
            np.testing.assert_allclose(z[:, 5, 0], w+k*(h-w), atol=1e-7)
        print(s, phase, post, "mean vectors", np.round(z.mean(0), 6))
        print(s, phase, post, "relative growth", np.round(z[:, 5].mean(0)/z[:, 3].mean(0)-1, 6))
        for name, meta in m["results"].items():
            x = a[name]
            assert len(x) == len(ids)
            summary(x, meta)
            np.testing.assert_allclose(x[:, 5].mean(dtype=float), meta["win"])
            print(s, phase, name, "AP", round(meta["ap_p"][0], 5), "source/miss", meta["source"], meta["misses"],
                  "corrected", int(((x[:, 1] > 0) & (a["original"][:, 1] == 0)).sum()),
                  "broken", int(((x[:, 1] == 0) & (a["original"][:, 1] > 0)).sum()))
        primary = "posterior" if post else "paired"
        x = a[primary].astype(float)
        for key in ("original", "gaussian", "reversed", "symmetric"):
            y = a[key].astype(float)
            print(s, primary, key, "AP", effect(x[:, 0]-y[:, 0], q),
                  "win", effect(x[:, 5]-y[:, 5], q), "source", effect((x[:, -2]<11)*1.-(y[:, -2]<11), q))
        return {k: np.array([v["ap_p"][0], v["win"], v["source"]/len(q), v["misses"]])
                for k, v in m["results"].items()}


def gate(panels, post):
    def avg(key):
        return np.mean([r[key] for r in panels], axis=0)
    if post:
        x = avg("posterior")
        return (all(r["posterior"][0] >= 75 for r in panels) and x[0] > avg("gaussian")[0]
                and all(x[2] > avg(k)[2] for k in ("original", "reversed")))
    x = avg("paired")
    return (all(r["paired"][0] > 75 for r in panels) and x[3] <= avg("original")[3]
            and all((x[:2] > avg(k)[:2]).all() for k in ("original", "reversed")))


def transfer(full):
    from experiments.static_patch_read.verify import CANONICAL

    diff = []
    for s, x in zip(SPLITS[:2], full, strict=True):
        f = CANONICAL/f"strict-{s}.npz"
        assert sha(f) == read(f.with_suffix(".json"))["npz_sha256"]
        with np.load(f) as b, np.load(DIR/f"post-full-{s}.npz") as r:
            for field in ("query_index", "class_id"):
                np.testing.assert_array_equal(b[field], r[field])
            strong = b["B1-601"][:, 0].mean(dtype=float)*100
        z = x["posterior"]
        diff.append((z[0]-75, z[0]-strong, z[0]-x["original"][0], z[2]-x["original"][2]))
    d = np.array(diff)
    print("versus 75, B1, locked AP and locked source rate", d)
    return bool((d[:, 0]>0).all() and (d[:, 1]>=5).all() and d[:, 2].mean()>0 and (d[:, 3]>0).all())


if __name__ == "__main__":
    for post in (False, True):
        panels = [check(s, post=post) for s in SPLITS[:2]]
        print("pilot", "posterior" if post else "prior", "advance", gate(panels, post))
        assert gate(panels, post) == post
    full = [check(s, "full", post=True) for s in SPLITS[:2]]
    print("TU eligible", transfer(full))
