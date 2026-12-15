"""Endpoint-preserving rotation audit. Rankings are stand-alone spatial diagnostics."""

import ast

import numpy as np

from experiments.sketched_word_switch.verify import DIR, ROOT, SPLITS, read, sha, effect

MAPS = ("direction", "chord", "bisector", "plane", "outside", "reflected", "advance",
        "midpoint", "magnitude", "raw")
FIELDS = ("before", "after", "angle", "outside_ratio", "outside_length", "path_length")
RANKS = ("within_rank", "global_rank", "source", "mean_other")


def panel(tag, labels, maps, ranks, sizes):
    diff = maps[:, 0]-maps[:, 1]
    win = 1-(ranks[:, :, 0]-1)/(sizes[:, None]-1)
    hits = ranks[:, :, 1]<11
    for i, name in enumerate(MAPS):
        print(tag, name, "gap", effect(diff[:, i], labels), "win/100", effect(win[:, i], labels),
              "within, hits", int((ranks[:, i, 0]<11).sum()), int(hits[:, i].sum()),
              "source-other", round((ranks[:, i, 2]-ranks[:, i, 3]).mean(), 6))
    actual, out = diff[:, 0], diff[:, 4]
    print(tag, "outside minus half", effect(out-.5*actual, labels),
          "ratio", out.mean()/actual.mean())
    for k in (3, 5, 6, 8):
        print(tag, "actual vs", MAPS[k], "win", effect(100*(win[:, 0]-win[:, k]), labels),
              "hits", effect(100*(hits[:, 0].astype(float)-hits[:, k]), labels))


def check(s):
    f, old = DIR/f"plane-{s}.json", DIR/f"switch-{s}.json"
    m, peer = read(f), read(old)
    for p in (f, old):
        assert sha(p.with_suffix(".npz"))==read(p)["npz_sha256"]
    for key in ("seed", "device", "branch", "split", "anchors", "queries", "photos", "classes", "coverage"):
        assert m[key]==peer[key]
    script = "experiments/sketched_word_switch/plane.py"
    assert m["commit"]=="fa061b786267df836135fee68aee1482a680548c" and {script, "tf_sbir/word_switch_plane.py"}.issubset(m["sources"])
    assert (tuple(m["maps"]), tuple(m["fields"]), tuple(m["ranks"]))==(MAPS, FIELDS, RANKS)
    for k, v in m["sources"].items():
        assert v==(peer["sources"][k] if k=="checkpoint" else sha(ROOT/k)), k
    tree = ast.parse((ROOT/script).read_text(encoding="utf8"))
    expected, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id=="PLAN"]
    assert expected==m["plan"]
    assert len(m["errors"])==7 and max(m["errors"])<1e-4 and max(m["errors"][:3])<1e-8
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
        np.testing.assert_allclose(x[:, -1], 2*np.sin(x[:, 2]/2), atol=1e-5)
        for i, j in ((0, 4), (8, 1), (9, 2)):
            np.testing.assert_allclose(data[:, :, i], y[:, :, j], atol=.0001)
        np.testing.assert_allclose(data[:, :, 0], data[:, :, 3]+data[:, :, 4], atol=1e-10)
        np.testing.assert_allclose(data[:, :, 3], data[:, :, 1]+data[:, :, 2], atol=1e-10)
        np.testing.assert_allclose(data[:, :, 5], data[:, :, 3]-data[:, :, 4], atol=1e-10)
        print(s, "errors", m["errors"], "median outside ratio", np.median(x[:, 3]))
        switched = b["levels"][src, 7].astype(bool)
        np.testing.assert_allclose(z[switched, 1, 2], z[switched, 6, 2], atol=1e-5)
        for tag, use in (("switch", switched), ("retained", ~switched),
                         ("all", np.ones(len(src), dtype=bool))):
            panel(tag, labels[use], data[use], z[use], sizes[use])


if __name__=="__main__":
    for split in SPLITS[:2]:
        check(split)
