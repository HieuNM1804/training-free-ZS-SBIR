"""Validate every archived retrieval row, the Sketchy selection and independent API replay."""

import numpy as np

from experiments.layernorm_fiber.verify import PROTOCOL, ROOT, RESULTS, SPLITS, read, sha, paired


FOLDER = ROOT / "docs/results/local-lexical-agreement/results"
LOCK = "3b5adf1240998ca606be96295a089bf303f964af91c08c795065c3db36cedcbf"
COMMIT = "5154ce0bcacb4bf58491f67fa72009a95c29e070"
PRIMARY = "agree_first_before"
REFERENCE = "601/10/601/30"


def file(stem, split):
    return FOLDER / f"{stem}-{split}.json"


def verify_selection(stem, doc, estimates):
    files = [file(stem, s) for s in SPLITS[:2]]
    assert doc.get("files", doc.get("pilot")) == [sha(p) for p in files]
    for k, expected in estimates.items():
        observed = np.mean([read(p)["scores"][k] for p in files], axis=0)
        np.testing.assert_allclose(expected, observed, rtol=0, atol=1e-8)
    return max(estimates, key=lambda k: tuple(estimates[k]))


def verified(split, stem, base, codes):
    f = file(stem, split)
    r = read(f)
    n, m = PROTOCOL[split]
    assert r["coverage"] == base["coverage"] and r["bank"] == base["bank"] and r["photos"] == m
    assert r["seed"] == 42 and r["split"] == split
    assert r["npz_sha256"] == sha(f.with_suffix(".npz"))
    for rel, value in r["sources"].items():
        assert sha(ROOT / rel) == value, rel
    with np.load(f.with_suffix(".npz"), allow_pickle=False) as raw:
        a = {key: raw[key] for key in raw.files}
    ids = a["query_index"]
    assert len(ids) == r["queries"] and np.all(np.diff(ids) > 0) and ids[0] >= 0 and ids[-1] < n
    np.testing.assert_array_equal(a["class_id"], codes[ids])
    if r.get("phase") == "pilot":
        np.testing.assert_array_equal(np.bincount(a["class_id"]), np.full(len(r["classes"]), 32))
    else:
        np.testing.assert_array_equal(ids, np.arange(n))
    scores = {"scores": r["scores"]} if stem == "pixel" else r["scores"]
    for key, val in scores.items():
        assert a[key].shape == (len(ids), 2) and np.all((a[key] >= 0) & (a[key] <= 1.000001))
        np.testing.assert_allclose(a[key].mean(0, dtype=float) * 100, val, atol=1e-7, rtol=0)
    return r, a


def check():
    lock = FOLDER / "local-lock.json"
    assert sha(lock) == LOCK
    chosen = read(lock)
    pilot = chosen["pilot"]
    assert chosen["primary"] == verify_selection("local", pilot, pilot["means"]) == PRIMARY
    assert verify_selection("local-full", chosen, chosen["means"]) == PRIMARY
    plan = read(FOLDER / "calibration-plan.json")
    assert plan["key"] == verify_selection("calibration-pilot", plan, plan["means"])
    assert len(plan["means"]) == 25
    for split in SPLITS:
        archived = RESULTS / f"reflection-{split}.json"
        base = read(archived)
        assert sha(archived.with_suffix(".npz")) == base["npz_sha256"]
        with np.load(archived.with_suffix(".npz")) as a:
            codes = a["class_id"]
            control = a["exchange/full"]
        r, tab = verified(split, "local-full", base, codes)
        assert r["sources"] == chosen["sources"] and r["pilot"] == pilot
        assert r["canonical"] == [PRIMARY, "control"]
        if split == "tuberlin":
            assert r["commit"] == COMMIT and r["lock"] == LOCK and len(r["scores"]) == 2
        np.testing.assert_array_equal(control, tab["control"])
        for key, ci in r["paired_ci"].items():
            delta = 100 * (tab[PRIMARY][:, 0].astype(float) - tab[key][:, 0])
            estimate = paired(delta, codes)
            np.testing.assert_allclose(estimate["class_ci"], ci, rtol=0, atol=1e-8)
            if key == "control":
                print(split, r["scores"][PRIMARY], estimate)
        api, replay = verified(split, "pixel", base, codes)
        assert api["reference"] == sha(file("local-full", split))
        assert api["sources"].items() >= r["sources"].items() and max(api["singleton"]) < 5e-4
        diff = replay["scores"].astype(float) - tab[PRIMARY]
        for key, value in (("maximum_absolute_delta", np.abs(diff).max(0)),
                           ("mean_absolute_delta", np.abs(diff).mean(0)), ("delta_pp", 100 * diff.mean(0))):
            np.testing.assert_allclose(api[key], value, rtol=0, atol=1e-8)
        print("Pixel", api["scores"], api["delta_pp"])
        if split == "tuberlin":
            continue
        verified(split, "local", base, codes)
        verified(split, "calibration-pilot", base, codes)
        rec, panel = verified(split, "calibration-full", base, codes)
        assert rec["sources"] == plan["sources"] and rec["selected"] == plan["key"]
        np.testing.assert_array_equal(tab[PRIMARY], panel[REFERENCE])
        print("B1", plan["key"], rec["scores"][plan["key"]])
        research, v = verified(split, "spatial-test", base, codes)
        assert research["prior"] == sha(file("local-full", split).with_suffix(".npz"))
        np.testing.assert_array_equal(tab["control"], v["control"])
        np.testing.assert_array_equal(tab[PRIMARY], v[PRIMARY])
        valid = v["eligible"] & v["change"]
        assert int(valid.sum()) == research["flipped"] and int(v["eligible"].sum()) == research["eligible"]
        np.testing.assert_array_equal(v["change"], v["choices"][:, 0] != v["choices"][:, 1])
        for key, summary in research["predictions"].items():
            pairs = v[key + "_pair"]
            win = (pairs[:, 1] > pairs[:, 0]).astype(float) + .5 * (pairs[:, 1] == pairs[:, 0])
            np.testing.assert_array_equal(win, v[key + "_win"])
            result = paired(100 * win[valid], codes[valid])
            np.testing.assert_allclose(result["mean"], 100 * summary["rate"], rtol=0, atol=1e-8)
            np.testing.assert_allclose(result["class_ci"], summary["interval"], rtol=0, atol=1e-8)
        target = file("targets", split)
        t = read(target)
        assert t["reference"] == research["npz_sha256"] and t["npz_sha256"] == sha(target.with_suffix(".npz"))
        assert t["bank"] == base["bank"] and t["coverage"] == base["coverage"]
        assert t["permutations"] == 4 and t["seed"] == 42
        for rel, value in t["sources"].items():
            assert sha(ROOT / rel) == value, rel
        with np.load(target.with_suffix(".npz")) as trials:
            np.testing.assert_array_equal(trials["valid"], valid)
            np.testing.assert_array_equal(trials["class_id"], codes)
            np.testing.assert_array_equal(trials["query_index"], v["query_index"])
            for key, summary in t["results"].items():
                role, pair = key.split("/")
                x = trials[key]
                assert x.shape == (len(codes), 4)
                if role == "sketch":
                    field = {"instance": "redraw", "class": "class", "other_class": "unrelated"}[pair]
                    np.testing.assert_array_equal(x[:, 0], v[field + "_win"])
                elif pair == "instance":
                    np.testing.assert_array_equal(x, np.repeat(v["source_win"][:, None], 4, axis=1))
                obs = x[valid].mean(1, dtype=float)
                null = trials[role + "/other_class"][valid].mean(1, dtype=float)
                uplift = paired(100 * (obs - null), codes[valid])
                np.testing.assert_allclose([summary["win"], summary["gain"]], [obs.mean() * 100, uplift["mean"]])
                np.testing.assert_allclose(summary["interval"], uplift["class_ci"])
                if pair == "instance":
                    print(key, "vs unrelated", uplift)
    print("Verified selection, row coverage, per-query scores, paired contrasts and pixel replay.")


if __name__ == "__main__":
    check()
