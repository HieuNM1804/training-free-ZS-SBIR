"""Validate the pilot against the original weak and strong readouts."""

import numpy as np

from experiments.static_patch_read.verify import ROOT, DIR as OLD, SPLITS, read, sha, effect, summary

DIR = ROOT/"docs/results/sketch-contrast-transport/results"
KEYS = ("native", "protect", "permuted", "through", "both", "keep", "shared")


def check(s, phase="pilot", fraction=False):
    label = "fraction" if fraction else "contrast"
    target = "fraction" if fraction else "protect"
    f, ref = DIR/f"{label}-{phase}-{s}.json", OLD/f"full-{s}.json"
    m, previous = read(f), read(ref)
    assert m["branch"] == "research/sketch-contrast-transport" and m["phase"] == phase
    assert m["commit"] == ("4768ff4f097bd6fa57f2c73f5a9803664f9008fa" if fraction else "f61d79b92c12fc17914b3ccd85ca8a848cc1ca3a")
    assert max(m["error"]) < 1e-4 and m["npz_sha256"] == sha(f.with_suffix(".npz"))
    assert previous["npz_sha256"] == sha(ref.with_suffix(".npz"))
    for k in ("split", "classes", "queries", "photos", "columns", "coverage", "bank", "anchors", "device", "seed"):
        assert m[k] == previous[k]
    for k, h in m["sources"].items():
        archived = "experiments/sketch_contrast_transport/fraction_initial.py"
        src = archived if k == "tf_sbir/sketch_contrast_fraction.py" else k
        assert h == (previous["sources"][k] if k == "checkpoint" else sha(ROOT/src)), k
    if fraction:
        replay = DIR.parent/"stable"/"results"/f.name
        stable = read(replay)
        assert stable["commit"] == "aca92ddbb3d8b9221e6153f58b9f5b83c5420498"
        assert stable["npz_sha256"] == sha(replay.with_suffix(".npz"))
        assert set(stable["sources"]) == set(m["sources"])
        for k, h in stable["sources"].items():
            assert h == (previous["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
        for k in set(m)-{"commit", "npz_sha256", "sources"}:
            assert stable[k] == m[k], k
        with np.load(f.with_suffix(".npz")) as x, np.load(replay.with_suffix(".npz")) as y:
            assert set(x.files) == set(y.files)
            for k in x.files:
                np.testing.assert_array_equal(x[k], y[k], err_msg=k)
        print(s, "stable replay is identical, including contrast fractions")
    with np.load(f.with_suffix(".npz")) as a, np.load(ref.with_suffix(".npz")) as b:
        names = ("native", "fraction", "permuted", "opposite", "direction") if fraction else KEYS
        keys = names if phase == "pilot" else names[:3]
        idx = np.flatnonzero(b["pilot"]) if phase == "pilot" else np.arange(m["queries"])
        assert len(idx) == m["panel"] and len(m["results"]) == len(keys)*3
        for k in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[k], b[k][idx])
        for k in ("visual", "combined"):
            x = a["native_"+k]
            z = b[k+"_static"][idx]
            e = np.abs(x[:, :2]-z[:, :2])
            print(s, k, "replay error mean / max", e.mean(0), e.max(0))
            assert e.mean(0).max() < 2e-5 and e.max() < .010001
            np.testing.assert_array_equal(x[:, -2]<11, z[:, -2]<11)
        q = a["class_id"]
        if fraction:
            z = a["ratio"]
            assert tuple(m["variants"]) == keys and z.shape == (len(idx), len(keys), 8, 3)
            assert np.isfinite(z).all() and z.min() >= 0 and z.max() <= 1.00001
            assert z[:, 0, :, 2].max() == 0.
            print(s, "native incoming and post-write fractions", np.round(z[:, 0, :, :2].mean(0), 4))
            print(s, "mean relative change", np.round(z[:, 1, :, 2].mean(0), 4))
            with np.load(DIR/f"contrast-pilot-{s}.npz") as r:
                for kind in ("visual", "layout", "combined"):
                    k = "native_"+kind
                    base = a[k][np.searchsorted(idx, r["query_index"])]
                    e = abs(base[:, :2]-r[k][:, :2])
                    assert e.mean(0).max() < 2e-5 and e.max() < .010001
                    np.testing.assert_array_equal(base[:, -2]<11, r[k][:, -2]<11)
        res = {}
        for tag in keys:
            row = []
            for kind in ("layout", "visual", "combined"):
                k = tag+"_"+kind
                x, meta = a[k].astype(float), m["results"][k]
                assert len(x) == len(q)
                summary(x, meta)
                np.testing.assert_allclose(meta["win"], x[:, 5].mean())
                row.append([x[:, 0].mean()*100, x[:, 5].mean()*100, meta["source"], meta["misses"]])
            res[tag] = np.array(row)
            print(s, tag, "AP / win / top10 / zero", np.round(row, 5).tolist())
        for base in ("native", "permuted"):
            for kind in ("layout", "visual", "combined"):
                x, y = a[target+"_"+kind], a[base+"_"+kind]
                print(s, target, "minus", base, kind, "AP", effect(x[:, 0]-y[:, 0], q),
                      "win", effect(x[:, 5]-y[:, 5], q))
        return res


def advance(panels, target="protect"):
    def measurements(name):
        return np.mean([x[name][[1, 2, 0], [0, 0, 1]] for x in panels], axis=0)
    return (all(x[target][2, 0]>75 for x in panels) and
            all((measurements(target)>measurements(k)).all() for k in ("native", "permuted")))


if __name__ == "__main__":
    results = [check(s) for s in SPLITS[:2]]
    assert not advance(results)
    print("original advance", advance(results))
    new = [check(s, fraction=True) for s in SPLITS[:2]]
    print("fraction advance", advance(new, "fraction"))
