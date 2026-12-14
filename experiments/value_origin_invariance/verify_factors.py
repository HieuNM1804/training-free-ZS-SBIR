"""Validate 22 diagnostic cells and compute average effects over all six orders."""

from itertools import permutations, product

import numpy as np

from experiments.value_origin_invariance.verify import DIR, ROOT, SPLITS, read, sha, summary, effect


def contributions(table):
    total = np.zeros((3, len(table["000"]), 2))
    for order in permutations(range(3)):
        bits = list("000")
        v = table["000"]
        for j in order:
            bits[j] = "1"
            z = table["".join(bits)]
            total[j] += z-v
            v = z
    parts = total/6
    np.testing.assert_allclose(parts.sum(0), table["111"]-table["000"], atol=1e-12)
    return parts


def check(s):
    p, previous = DIR/f"factors-pilot-{s}.json", DIR/f"origins-pilot-{s}.json"
    m, ref = read(p), read(previous)
    assert m["commit"] == "b10385c5c68e30b32cda741641fff5dbc2449a57" and m["phase"] == "pilot"
    assert len(m["error"]) == 8 and max(m["error"]) < 1e-4
    for f in (p, previous):
        assert sha(f.with_suffix(".npz")) == read(f)["npz_sha256"]
    for k in ("branch", "split", "classes", "queries", "photos", "panel", "columns", "coverage",
              "bank", "anchors", "device", "seed", "offset"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    origins = ("native", "folded", "mirror")
    bits = ["".join(x) for x in product("01", repeat=3)]
    assert m["keys"] == ["shared"]+[name+idx for name in origins for idx in bits[1:]]
    assert len(m["results"]) == 44
    with np.load(p.with_suffix(".npz")) as a, np.load(previous.with_suffix(".npz")) as b:
        for key in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[key], b[key])
        q = a["class_id"]
        print(s, "errors", m["error"])
        for role, n in (("seen", 4096), ("sketch", len(q)), ("photo", m["photos"])):
            z = a[role].astype(float)
            assert z.shape == (n, 3, 4) and np.isfinite(z).all() and z.min() >= 0
            assert np.ptp(z[:, :, 1], axis=0).max() < 1e-6
            assert np.ptp(z[:, :, 3], axis=1).max() < 1e-6
            if role == "seen":
                np.testing.assert_allclose(z[:, :, 0].mean(0), 1, atol=1e-6)
            print(s, role, np.round(z.mean(0), 6))
            if role == "photo":
                print(s, "source", np.round(z[a["source_id"]].mean(0), 6))
        for kind in ("visual", "combined"):
            v, c = {}, {}
            for tag in m["keys"]:
                key = tag+"_"+kind
                x, r = a[key].astype(float), m["results"][key]
                summary(x, r)
                assert len(x) == len(q)
                np.testing.assert_allclose(x[:, 5].mean(), r["win"])
                v[tag] = x[:, [0, 5]]
                old = {"shared": "quotient", "native111": "original", "folded111": "folded",
                       "mirror111": "mirror"}.get(tag)
                if old:
                    before = b[old+"_"+kind]
                    err = abs(x[:, :2]-before[:, :2])
                    print(s, kind, tag, "replay", err.mean(0), err.max(0))
                    assert err.mean(0).max() < 5e-5 and err.max() < .010001
                    np.testing.assert_array_equal(x[:, -2]<11, before[:, -2]<11)
            for name in origins:
                c[name] = contributions({idx: v["shared" if idx=="000" else name+idx] for idx in bits})
            c["difference"] = c["mirror"]-c["folded"]
            np.testing.assert_allclose(c["difference"].sum(0), v["mirror111"]-v["folded111"], atol=1e-12)
            for name, changes in c.items():
                for label, a1 in zip(("constant", "radius", "whitener", "net"), (*changes, changes.sum(0)), strict=True):
                    print(s, kind, name, label, "AP", effect(a1[:, 0], q), "win", effect(a1[:, 1], q))
            print(s, kind, "largest magnitude", np.argmax(abs(c["difference"][:, :, 0].mean(1))))


if __name__ == "__main__":
    for split in SPLITS[:2]:
        check(split)
