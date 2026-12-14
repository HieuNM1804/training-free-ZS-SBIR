"""Exhaustive six-factor attribution of archived scores. No choice of a winning formula."""

from itertools import permutations, product
from math import factorial

import numpy as np

from experiments.redistribution_text_transfer.verify import DIR as OLD, ROOT, SPLITS, read, sha, effect, summary

DIR = ROOT / "docs/results/word-order-transfer/results"
BITS = tuple(product((0, 1), repeat=6))
AXES = ["sketch_first", "sketch_rest", "sketch_mass", "photo_first", "photo_rest", "photo_mass"]


def attribution(table):
    z = np.zeros((len(table[(0,)*6]), 6))
    for order in permutations(range(6)):
        state = [0]*6
        for axis in order:
            previous = table[tuple(state)]
            state[axis] = 1
            z[:, axis] += table[tuple(state)]-previous
    z /= factorial(6)
    np.testing.assert_allclose(z.sum(1), table[(1,)*6]-table[(0,)*6], atol=1e-11)
    return z


def check(split):
    p = DIR / f"order-{split}.json"
    old = OLD / f"text-{split}.json"
    m, other = read(p), read(old)
    assert m["commit"] == "a29d7fc2a331a979bbc82d91284976f05014a20e"
    assert m["branch"] == "research/word-order-transfer" and m["axes"] == AXES
    for k in ("device", "queries", "photos", "columns", "classes", "seed", "split",
              "coverage", "k", "beta", "anchors", "pilot"):
        assert m[k] == other[k], k
    assert m["npz_sha256"] == sha(p.with_suffix(".npz")) and m["replay"] < 1e-4
    assert other["npz_sha256"] == sha(old.with_suffix(".npz"))
    for key, digest in m["sources"].items():
        assert digest == (other["sources"][key] if key == "checkpoint" else sha(ROOT / key)), key
    with np.load(p.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as b:
        for field in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[field], b[field])
        labels = a["class_id"]
        assert (np.bincount(labels) == 32).all()
        for role, n in (("sketch", len(labels)), ("photo", m["photos"])):
            s = a[role]
            assert np.isfinite(s).all() and s.shape == (n, 6)
            assert ((s[:, 3] > 0) & (s[:, 3] <= 1)).all() and np.abs(s[:, 4]).max() < 1e-8
            np.testing.assert_allclose(s[:, :2], b[role][:, [0, 2], 0], atol=2e-5)
            np.testing.assert_array_equal(s[:, 2], b[role][:, 2, 2])
            print(split, role, "changed first", int((s[:, 2] == 0).sum()),
                  "reduced entropy", int((s[:, 3] < 1).sum()), "max error", s[:, 4].max())
        assert len(m["results"]) == 134
        for key, meta in m["results"].items():
            summary(a[key], meta)
        # The text multiplier remains native in all joint rows.
        replay = {"word_000000": "word_00", "word_111111": "word_22",
                  "word_111000": "word_20", "word_000111": "word_02",
                  "joint_000000": "joint_00", "joint_111111": "native_text_22"}
        for key, prior in replay.items():
            err = abs(a[key][:, :2]-b[prior][:, :2])
            print(split, "endpoint", key, err.max(0), err.mean(0))
            assert err.mean(0, dtype=float).max() < 5e-5 and err[:, 0].max() < .01 and err[:, 1].max() < .010001
        for part in ("word", "joint"):
            cube = {k: a[part+"_"+"".join(map(str, k))][:, 0].astype(float) for k in BITS}
            base = cube[(0,)*6]
            changes = attribution(cube)
            kept = a["sketch"][:, 2] == 1
            np.testing.assert_allclose(changes[kept, 0], 0, atol=1e-12)
            for i, key in enumerate(AXES):
                print(split, part, key, effect(changes[:, i], labels))
            for j, key in enumerate(("first", "rest", "mass")):
                y = changes[:, j]+changes[:, j+3]
                print(split, part, "sum", key, effect(y, labels))
            for tag in ("000000", "111111", "111000", "100100", "110110", "001001",
                        "010010", "entropy", "entropy_sketch", "entropy_photo"):
                x = a[part+"_"+tag][:, 0].astype(float)
                print(split, part, tag, round(100*x.mean(), 5), effect(x-base, labels))
            for name, mask in (("same", kept), ("changed", ~kept)):
                y = (cube[1, 1, 1, 0, 0, 0]-base)[mask]
                order = (cube[1, 1, 0, 0, 0, 0]-base)[mask]
                profile = (cube[0, 0, 1, 0, 0, 0]-base)[mask]
                first = .5*(order+y-profile)
                print(split, part, name, "order", effect(first, labels[mask]),
                      "mass", effect(y-first, labels[mask]))


if __name__ == "__main__":
    for s in SPLITS[:2]:
        check(s)
