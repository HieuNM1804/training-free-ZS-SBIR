"""Test whether fixing the query still helps with the full affine update."""

import numpy as np

from experiments.value_origin_invariance.verify import DIR, ROOT, SPLITS, read, sha, summary, effect

ORIGINS = ("original", "folded", "mirror", "quotient", "complete")


def check(s, phase="pilot"):
    p, previous = DIR/f"message-{phase}-{s}.json", DIR/f"origins-pilot-{s}.json"
    m, ref = read(p), read(previous)
    assert m["commit"] == "98b72061453f070481aea1751d19ce03ee108d2f" and m["phase"] == phase
    assert len(m["error"]) == 9 and max(m["error"]) < 1e-4 and max(m["error"][5:]) < 1e-9
    for f in (p, previous):
        assert sha(f.with_suffix(".npz")) == read(f)["npz_sha256"]
    for k in ("branch", "split", "classes", "queries", "photos", "columns", "coverage",
              "bank", "anchors", "device", "seed", "offset"):
        assert m[k] == ref[k]
    for k, h in m["sources"].items():
        assert h == (ref["sources"][k] if k == "checkpoint" else sha(ROOT/k)), k
    assert m["keys"] == [name+"_"+t for t in ("fixed", "current") for name in ORIGINS]
    assert len(m["results"]) == 20
    with np.load(p.with_suffix(".npz")) as a, np.load(previous.with_suffix(".npz")) as b:
        idx = b["query_index"] if phase == "full" else slice(None)
        for key in ("query_index", "class_id", "source_id"):
            np.testing.assert_array_equal(a[key][idx], b[key])
        q = a["class_id"]
        assert len(q) == m["panel"] == (ref["panel"] if phase == "pilot" else ref["queries"])
        print(s, "bias", m["bias"], "errors", m["error"])
        stats = {}
        for kind in ("visual", "combined"):
            effects = {}
            for tag in m["keys"]:
                key = tag+"_"+kind
                x, r = a[key].astype(float), m["results"][key]
                summary(x, r)
                assert len(x) == len(q)
                np.testing.assert_allclose(x[:, 5].mean(), r["win"])
                stats[key] = np.array([r["ap_p"][0], r["misses"], r["source"], 100*r["win"]])
                print(s, key, "AP,miss,source,win", np.round(stats[key], 5))
                name, state = tag.split("_")
                if state == "fixed" and name != "complete":
                    before = b[name+"_"+kind]
                    err = abs(x[idx, :2]-before[:, :2])
                    assert err.mean(0).max() < 5e-5 and err.max() < .010001
                    np.testing.assert_array_equal(x[idx, -2]<11, before[:, -2]<11)
            for name in ORIGINS:
                fixed = a[name+"_fixed_"+kind].astype(float)
                d = effects[name] = fixed-a[name+"_current_"+kind]
                print(s, kind, name, "fixed minus current", effect(d[:, 0], q), "win", effect(d[:, 5], q))
            delta = a["complete_fixed_"+kind].astype(float)-a["original_fixed_"+kind]
            print(s, kind, "new minus old", effect(delta[:, 0], q), "win", effect(delta[:, 5], q))
            interaction = effects["mirror"]-effects["folded"]
            print(s, kind, "origin interaction", effect(interaction[:, 0], q))
        return stats


def advance(results):
    def avg(tag):
        return np.mean([r[tag] for r in results], axis=0)
    x, y = avg("complete_fixed_combined"), avg("original_fixed_combined")
    return (all(r["complete_fixed_combined"][0]>75 for r in results) and x[1]<=y[1] and x[0]>y[0]
            and avg("complete_fixed_visual")[0]>avg("original_fixed_visual")[0])


if __name__ == "__main__":
    reports = [check(s) for s in SPLITS[:2]]
    print("advance", advance(reports))
