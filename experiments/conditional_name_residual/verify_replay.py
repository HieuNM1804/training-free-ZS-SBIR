"""Audit compact pixel scores against the previous locked reader on the same original rows."""

import numpy as np

from experiments.static_patch_read.verify import CANONICAL, DIR as OLD, ROOT, summary
from experiments.conditional_name_residual.verify import DIR, SPLITS, read, sha, effect


DIGEST = "33694260660ae069731f0fecc406bcddd22cb1682aaf9a3a182dd30387e2b0cc"


def check(s, frozen=None):
    tu = s == "tuberlin"
    file, old, strong = DIR/f"pixel-{s}.json", OLD/f"replay-{s}.json", CANONICAL/f"strict-{s}.json"
    m, b, ref = read(file), read(old), read(strong)
    assert m["lock"] == (DIGEST if tu else None) and max(m["errors"].values()) < 1e-4
    for path in (file, old, strong):
        assert sha(path.with_suffix(".npz")) == read(path)["npz_sha256"]
    for key in ("classes", "queries", "photos", "split", "bank", "coverage", "anchors", "device", "seed"):
        assert m[key] == b[key], key
    assert m["commit"]=="eaa81692753b78158a0bb9f410e6269579664dc9" and m["branch"]=="research/conditional-name-residual"
    assert m["lock"] is None or frozen is not None
    if frozen is not None:
        for k in ("anchors", "commit", "seed", "branch", "sources"):
            assert m[k] == frozen[k]
    assert np.isfinite(list(m["maxima"].values())).all()
    print(s, "score peaks", m["maxima"])
    for k, v in m["sources"].items():
        assert v == (b["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    with np.load(file.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as base, np.load(
            strong.with_suffix(".npz")) as reference:
        for key in ("class_id", "query_index"):
            np.testing.assert_array_equal(a[key], base[key])
            np.testing.assert_array_equal(a[key], reference[key])
        q, y, x = a["class_id"], a["original"].astype(float), a["outside"].astype(float)
        assert len(q) == m["queries"] and x.shape == y.shape and len(x) == len(q)
        np.testing.assert_array_equal(y, base["combined_static"])
        b1 = reference["B1-601"].astype(float)
        scores = b1[:, :2].mean(0)*100
        np.testing.assert_allclose(scores, ref["results"]["B1-601"]["scores"])
        for tag in ("original", "outside"):
            summary(a[tag], m["results"][tag], not tu)
        print(s, "B1", scores, m["results"])
        for name, previous in (("B1", b1), ("static", y)):
            print(s, name, "delta AP", effect(x[:, 0]-previous[:, 0], q),
                  "delta precision", effect(x[:, 1]-previous[:, 1], q))
        if not tu:
            if frozen is not None:
                assert sha(strong) == frozen["reference_sha256"][s]
                np.testing.assert_allclose(scores[0], frozen["strong"][s])
            with np.load(DIR/f"conditional-full-{s}.npz") as experiment:
                np.testing.assert_array_equal(a["source_id"], base["source_id"])
                for key in ("source_id", "query_index", "class_id"):
                    np.testing.assert_array_equal(a[key], experiment[key])
                for tag in ("original", "outside"):
                    z, r = a[tag], experiment[tag]
                    err = abs(z[:, :2]-r[:, :2])
                    assert err.mean(0).max() < 2e-5 and err.max() < .010001
                    np.testing.assert_array_equal(z[:, -2] < 11, r[:, -2] < 11)
                    np.testing.assert_array_equal(z[:, 1] == 0, r[:, 1] == 0)
                    print(s, tag, "mean and max absolute error", err.mean(0), err.max(0))
            assert x[:, 0].mean() > .75 and (x[:, 0]-b1[:, 0]).mean() >= .05
            print(s, "source wins", effect(x[:, 5]-y[:, 5], q),
                  "top ten", effect((x[:, -2]<11)*1.-(y[:, -2]<11), q))
        else:
            assert "source_id" not in a
        return np.array([scores[0], y[:, 0].mean()*100, x[:, 0].mean()*100])


def verify_lock():
    path = DIR/"transfer-lock.json"
    assert sha(path)==DIGEST
    m = read(path)
    assert m["commit"]=="eaa81692753b78158a0bb9f410e6269579664dc9" and m["config"]=="601/10/601/30"
    assert m["method"]=="outside" and m["evidence"]=="projected conditional names"
    assert m["seed"]==42 and m["anchors"]==4096 and m["branch"]=="research/conditional-name-residual"
    assert len(m["reports"])==4
    for phase in ("pilot", "full"):
        for split in SPLITS[:2]:
            f = DIR/f"conditional-{phase}-{split}.json"
            row = read(f)
            assert sha(f)==m["reports"][f.name]
            assert sha(f.with_suffix(".npz"))==row["npz_sha256"]
            assert row["plan"]==m["plan"] and row["split"]==split and row["phase"]==phase
            assert all(m["sources"][k]==v for k,v in row["sources"].items())
    from experiments.conditional_name_residual import verify, verify_full
    assert verify.decision([verify.check(s) for s in SPLITS[:2]])
    assert verify_full.full_decision([verify_full.examine(s) for s in SPLITS[:2]])
    return m


if __name__=="__main__":
    lock = verify_lock()
    scores = [check(s, lock) for s in SPLITS]
    print("Equal-split B1, WG, conditional residual", np.mean(scores, axis=0))
