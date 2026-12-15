"""Verify the two subspaces and the crossed same-class word decisions."""

import ast

import numpy as np

from experiments.sketched_word_switch.verify import DIR, ROOT, SPLITS, read, sha, effect

MAPS = ("direction", "plane", "outside", "profile", "spatial_rest", "induced",
        "free", "fixed", "reversed")
FIELDS = ("before", "after", "outside_length", "profile_length", "free_length", "switched")
RANKS = ("within_rank", "global_rank", "source", "mean_other")
PAIRS = ("self", "other", "margin", "win", "different", "count")
EFFECTS = ("outside", "spatial_rest", "free")


def panel(tag, labels, x, z, sizes, sources, choices, swap):
    counts = np.bincount(labels)[labels]-np.bincount(sources)[sources]
    valid = counts>0
    assert (swap[~valid]==0).all()
    changes = x[:, 0]-x[:, 1]
    wins = 1-(z[:, :, 0]-1)/(sizes[:, None]-1)
    for j, name in enumerate(MAPS):
        print(tag, name, "gap", effect(changes[:, j], labels), "win", effect(100*wins[:, j], labels),
              "hits", int((z[:, j, 1]<11).sum()))
    print(tag, "H1 ratio", changes[:, 3].mean()/changes[:, 2].mean(),
          "profile minus half", effect(changes[:, 3]-.5*changes[:, 2], labels))
    print(tag, "H3 win points vs reversed", effect(100*(wins[:, 0]-wins[:, 8]), labels),
          "vs fixed", effect(100*(wins[:, 0]-wins[:, 7]), labels))
    print(tag, "swap panel", valid.sum(), counts.sum(), "pairs")
    # Verify support and the amount of identical ordered word pairs without using scores.
    ids, inverse = np.unique(np.column_stack((labels, choices)), axis=0, return_inverse=True)
    not_same = np.bincount(labels)[labels]-np.bincount(inverse.flatten())[inverse.flatten()]
    np.testing.assert_allclose(swap[valid, 0, 4]*counts[valid], not_same[valid], atol=1e-8)
    from experiments.photo_preference_depth.verify import ci
    groups = np.bincount(labels, weights=counts)
    def ratio(v):
        use = groups>0
        return ci(np.bincount(labels, weights=counts*v)[use]/groups[use], groups[use])
    for col, j in enumerate((2, 4, 6)):
        stats = swap[:, col]
        np.testing.assert_array_equal(counts, stats[:, 5])
        np.testing.assert_allclose(stats[valid, 0], changes[valid, j], atol=.001)
        # The symmetric pairing gap averages exactly to diagonal minus off diagonal.
        np.testing.assert_allclose(np.bincount(labels, weights=counts*(stats[:, 0]-stats[:, 1]-stats[:, 2])),
                                   0., atol=1e-6)
        assert (stats[:, 3:5]>=0).all() and (stats[:, 3:5]<=1).all()
        print(tag, EFFECTS[col], "self", ratio(stats[:, 0]), "other", ratio(stats[:, 1]),
              "net", ratio(stats[:, 2]), "assignment win", ratio(100*stats[:, 3]))
    print(tag, "fraction different", ratio(swap[:, 0, 4]))


def check(s):
    f, old = DIR/f"spatial-{s}.json", DIR/f"plane-{s}.json"
    m, peer = read(f), read(old)
    for p in (f, old):
        assert sha(p.with_suffix(".npz"))==read(p)["npz_sha256"]
    for key in ("seed", "device", "branch", "split", "anchors", "queries", "photos", "classes", "coverage"):
        assert m[key]==peer[key]
    script = "experiments/sketched_word_switch/spatial.py"
    assert m["commit"]=="adb7a03c28eba233272620d660fcb10bf84a8457" and {script, "tf_sbir/word_switch_spatial.py"}.issubset(m["sources"])
    assert (tuple(m["maps"]), tuple(m["fields"]), tuple(m["ranks"]))==(MAPS, FIELDS, RANKS)
    for k, v in m["sources"].items():
        assert v==(peer["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    expected, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert expected==m["plan"]
    assert m["replay"]<1e-3 and tuple(m["pairs"])==PAIRS and tuple(m["effects"])==EFFECTS
    assert len(m["errors"])==8 and max(m["errors"])<1e-4 and max(m["errors"][:3])<1e-8
    with np.load(f.with_suffix(".npz")) as a, np.load(old.with_suffix(".npz")) as b:
        for key in ("class_id", "source_id", "query_index", "donor_count", "decision"):
            np.testing.assert_array_equal(a[key], b[key])
        assert all(np.isfinite(a[k]).all() for k in a.files)
        data, x, z, y = a["comparisons"], a["levels"], a["ranks"].astype(float), b["comparisons"]
        labels, src = a["class_id"], a["source_id"]
        assert data.shape==(len(labels), 2, len(MAPS)) and z.shape==(len(labels), len(MAPS), len(RANKS))
        assert x.shape==(m["photos"], len(FIELDS)) and a["sizes"].sum()==m["photos"]
        sizes = a["sizes"][labels]
        assert (z[:, :, 0]>=1).all() and (z[:, :, 0]<=sizes[:, None]).all()
        assert (z[:, :, 0]<=z[:, :, 1]).all() and z[:, :, 1].max()<=m["photos"]
        np.testing.assert_allclose(x[:, :2], b["levels"][:, :2], atol=1e-4)
        assert x[:, 3].min()>=0 and (x[:, 3]-x[:, 2]).max()<=1e-10
        np.testing.assert_allclose(data[:, :, :3], y[:, :, [0, 3, 4]], atol=1e-10)
        np.testing.assert_allclose(data[:, :, 3]+data[:, :, 4], data[:, :, 2], atol=1e-10)
        np.testing.assert_allclose(data[:, :, 5]+data[:, :, 6], data[:, :, 4], atol=1e-10)
        np.testing.assert_allclose(data[:, :, 7]+data[:, :, 6], data[:, :, 0], atol=1e-10)
        np.testing.assert_allclose(data[:, :, 7]-data[:, :, 6], data[:, :, 8], atol=1e-10)
        np.testing.assert_allclose(z[:, :3], b["ranks"][:, [0, 3, 4]], atol=1e-6)
        print(s, "errors", m["errors"], "replay", m["replay"])
        switched = x[src, -1].astype(bool)
        for tag, use in (("switch", switched), ("retained", ~switched)):
            panel(tag, labels[use], data[use], z[use], sizes[use], src[use], a["decision"][src[use]],
                  a["swap"][use])


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
