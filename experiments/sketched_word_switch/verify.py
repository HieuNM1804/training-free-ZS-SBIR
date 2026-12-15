"""Reconstruct the switched and retained panels plus all redraw pairs from saved contrasts."""

import ast

import numpy as np

from experiments.photo_preference_depth.verify import (DIR as BEFORE, ROOT, SPLITS, COUNTS,
                                                       read, sha, ci)


DIR = ROOT/"docs/results/sketched-word-switch/results"
MAPS = ("detail", "length", "raw", "share", "direction", "promoted", "prior",
        "drop", "drop_share", "drop_direction", "attention", "flip")
FIELDS = ("before", "after", "change", "new_gain", "old_gain", "drop_sum",
          "flip_count", "switch", "max_length", "drop_cosine")
VOTES = ("drawing", "photo", "drawing_win", "photo_win")
COLUMNS = MAPS+VOTES


def effect(v, labels):
    counts = np.bincount(labels)
    use = counts>0
    return ci(np.bincount(labels, weights=v)[use]/counts[use], counts[use])


def pairs(src):
    """Each unordered pair of different drawings of one source, exactly once."""
    ids = np.argsort(src, kind="stable")
    _, starts, counts = np.unique(src[ids], return_index=True, return_counts=True)
    a, b = [], []
    for i, n in zip(starts, counts, strict=True):
        j, k = np.triu_indices(n, 1)
        a.append(i+j)
        b.append(i+k)
    return ids[np.concatenate(a)], ids[np.concatenate(b)]


def panel(split, tag, src, labels, x, stats):
    own, reference = x[:, 0], x[:, 1]
    print(split, tag, len(src), "drawings", len(np.unique(src)), "sources",
          len(np.unique(labels)), "classes")
    print(tag, "levels", np.round(stats.mean(0), 6),
          "at least one deletion flips", effect((stats[:, 6]>0).astype(float), labels))
    diff = own-reference
    for j, col in enumerate(COLUMNS):
        print(tag, col, "actual vs donor", np.round(x[:, :, j].mean(0), 6),
              "gap", effect(diff[:, j], labels))
    print(tag, "direction minus half", effect(diff[:, 4]-.5*diff[:, 2], labels))
    print(tag, "drop direction minus half", effect(diff[:, 9]-.5*diff[:, 7], labels))
    left, right = pairs(src)
    assert len(left)==sum(c*(c-1)//2 for c in np.bincount(src))
    assert (left<right).all() and np.array_equal(src[left], src[right])
    draws = own[left]-own[right]
    groups = labels[left]
    print(tag, "redraw pairs", len(left))
    for k, name in enumerate(VOTES):
        y = draws[:, len(MAPS)+k]
        valid = y!=0
        print(tag, "redraw", name, "unequal", valid.sum(), "classes", len(np.unique(groups[valid])))
        concordance = .5+.5*np.sign(draws[valid, :len(MAPS)]*y[valid, None])
        for col in ("direction", "drop_direction", "length", "raw", "attention"):
            j = MAPS.index(col)
            print(tag, name, "redraw", col, effect(100*concordance[:, j], groups[valid]))
        print(tag, name, "redraw dir minus raw",
              effect(100*(concordance[:, 4]-concordance[:, 2]), groups[valid]))


def check(split):
    f = DIR/f"switch-{split}.json"
    old = BEFORE/f"depth-{split}.json"
    m, ref = read(f), read(old)
    assert m["commit"]=="c0c29615f84c37f840af51da29f60394bbcab9e1" and m["branch"]=="research/sketched-word-switch"
    assert m["anchors"]==0 and max(m["errors"][:4])<.001 and max(m["errors"][4:])<1e-4
    assert (tuple(m["maps"]), tuple(m["fields"]), tuple(m["votes"]))==(MAPS, FIELDS, VOTES)
    for key in ("split", "queries", "photos", "classes", "coverage", "seed", "device"):
        assert m[key]==ref[key]
    for p in (f, old):
        assert sha(p.with_suffix(".npz"))==read(p)["npz_sha256"]
    script = "experiments/sketched_word_switch/study.py"
    assert {script, "tf_sbir/sketched_word_switch.py", "tf_sbir/patch_logit_evidence.py"}.issubset(m["sources"])
    for key, val in m["sources"].items():
        assert val==(ref["sources"][key] if key=="checkpoint" else sha(ROOT/key)), key
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    plan, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert plan==m["plan"]
    with np.load(f.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as b:
        for key in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[key], b[key])
        assert all(np.isfinite(a[k]).all() for k in a.files)
        labels, src = a["class_id"], a["source_id"]
        counts = np.bincount(labels)[labels]-np.bincount(src)[src]
        np.testing.assert_array_equal(counts, a["donor_count"])
        assert counts.sum()==COUNTS[split][0]
        x, choices, levels = a["comparisons"], a["decision"], a["levels"]
        assert x.shape==(len(labels), 2, len(COLUMNS)) and levels.shape==(m["photos"], len(FIELDS))
        assert choices.shape==(m["photos"], 2) and (choices[:, 0]!=choices[:, 1]).all()
        assert choices.min()>=0 and choices.max()<601
        np.testing.assert_allclose(levels[:, 1]-levels[:, 0], levels[:, 2], atol=1e-5)
        np.testing.assert_allclose(levels[:, 3]-levels[:, 4], levels[:, 2], atol=.001)
        assert levels[:, 1].min()>=0 and (levels[:, 6]>=0).all() and levels[:, 6].max()<=49
        assert ((levels[:, 0]<0)==(levels[:, 7]>0))[levels[:, 0]!=0].all()
        np.testing.assert_allclose(x[:, :, 2], x[:, :, 3]+x[:, :, 4], atol=1e-4)
        np.testing.assert_allclose(x[:, :, 4], x[:, :, 5]-x[:, :, 6], atol=1e-4)
        np.testing.assert_allclose(x[:, :, 7], x[:, :, 8]+x[:, :, 9], atol=1e-4)
        np.testing.assert_allclose(x[:, :, 3], x[:, :, 1]*levels[src, None, 2], atol=.002)
        np.testing.assert_allclose(x[:, 0, -2:], .5+.5*np.sign(x[:, 0, -4:-2]), atol=1e-8)
        assert (x[:, :, -2:]>=0).all() and x[:, :, -2:].max()<=1
        idx = np.argsort(src, kind="stable")
        np.testing.assert_allclose(np.diff(x[idx, 1], axis=0)[np.diff(src[idx])==0], 0., atol=1e-9)
        print(split, "errors", m["errors"], "changed", int(levels[:, 7].sum()), "of", m["photos"])
        for tag, val in (("switch", 1), ("retained", 0)):
            keep = levels[src, 7]==val
            panel(split, tag, src[keep], labels[keep], x[keep], levels[src[keep]].astype(float))


if __name__=="__main__":
    for s in SPLITS[:2]:
        check(s)
