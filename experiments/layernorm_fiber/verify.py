"""Check source hashes, locked decisions and every archived score without image inference."""

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "docs/results/layernorm-fiber"
RESULTS = STUDY / "results"
SPLITS = ("sketchy_1", "sketchy_2", "tuberlin")
PROTOCOL = dict(sketchy_1=(14179, 17100), sketchy_2=(12694, 12552), tuberlin=(2130, 27262))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def paired(change, labels):
    classes, index = np.unique(labels, return_inverse=True)
    draws = np.random.default_rng(42).integers(len(classes), size=(5000, len(classes)))
    gains = np.bincount(index, weights=change)
    sizes = np.bincount(index)
    ci = np.quantile(gains[draws].sum(1) / sizes[draws].sum(1), [.025, .975])
    return {"mean": float(change.mean()), "class_ci": ci.tolist(), "positive_classes": int((gains > 0).sum())}


def independent(anchors):
    directory = STUDY / "independent"
    workers = [read(directory / f"worker-{j}.json") for j in (0, 1)]
    assert sum(w["rows"] for w in workers) == anchors["official_individual_files"]
    tests = {ds + "/" + side for ds in ("sketchy", "tuberlin") for side in ("sketch", "photo")}
    for worker in workers:
        assert set(worker["tests"]) == tests and max(worker["tests"].values()) < 5e-4
    for split in SPLITS:
        source = RESULTS / f"reflection-{split}.json"
        target = directory / f"replay-{split}.json"
        rec = read(target)
        original = read(source)
        assert rec["split"] == split and rec["reference"] == sha(source)
        assert (rec["queries"], rec["gallery"]) == PROTOCOL[split]
        assert rec["coverage"] == original["coverage"] and rec["bank"] == anchors["bank_sha256"]
        assert rec["sources"] == workers[0]["sources"] == workers[1]["sources"]
        for rel, value in rec["sources"].items():
            assert sha(ROOT / rel) == value, rel
        assert rec["npz_sha256"] == sha(target.with_suffix(".npz"))
        with np.load(source.with_suffix(".npz")) as x, np.load(target.with_suffix(".npz")) as y:
            np.testing.assert_array_equal(x["query_index"], y["query_index"])
            v = y["scores"].astype(float)
            assert v.shape == (rec["queries"], 2) and np.isfinite(v).all()
            change = v - x["exchange/full"]
            for key, val in (("scores", 100 * v.mean(0)), ("delta_pp", 100 * change.mean(0)),
                             ("mean_absolute_delta", np.abs(change).mean(0)),
                             ("maximum_absolute_delta", np.abs(change).max(0))):
                np.testing.assert_allclose(rec[key], val, rtol=0, atol=1e-10)
            print("Pixel replay", split, rec["scores"], rec["delta_pp"],
                  "changed precision", np.count_nonzero(change[:, 1]))


def check():
    audit = STUDY / "results-standard-rows"
    anchors = read(audit / "input-audit.json")["anchors"]
    assert anchors["original"] == anchors["rows"] == 4096 and anchors["rows_excluded"] == 0
    assert not anchors["used_photo_labels"] and not anchors["used_seen_sketches"]
    assert anchors["source"] == sha(ROOT / "experiments/fixed_photo_reference/bank.py")
    rows = read(audit / "original-rows-audit.json")["splits"]
    lock = RESULTS / "decision.json"
    reflect = RESULTS / "reflection-lock.json"
    receipt = read(RESULTS / "replay-receipt.json")
    assert receipt["lock"] == sha(lock) and not receipt["results_present"]
    assert sha(lock) == "ca43cf0bdaede73cf6413332abbbd084a6e50f22dfed76c171d563e1c77abc58"
    assert sha(reflect) == "39b604485ea54d7cf9dc63ae988001c0cc0029f8616e7894babd87035e260819"
    assert read(lock)["plan"] == sha(RESULTS / "plan.json")
    for entry, field, stem in ((lock, "inputs", "fiber-full"), (reflect, "full", "reflection"),
                               (reflect, "pilot", "routes-pilot"), (RESULTS / "plan.json", "inputs", "fiber-pilot")):
        assert read(entry)[field] == [sha(RESULTS / f"{stem}-{s}.json") for s in SPLITS[:2]]
    studies = ("angular-pilot", "angles", "factorial", "fiber-full", "fiber-pilot", "matched-sphere",
               "retune-full", "retune-pilot", "routes-pilot", "radial")
    required = {f"{name}-{s}" for name in studies for s in SPLITS[:2]}
    required.update(f"{name}-{s}" for name in ("canonical", "reflection") for s in SPLITS)
    checked = set()
    for file in sorted(RESULTS.glob("*.json")):
        rec = read(file)
        for rel, value in rec.get("sources", {}).items():
            assert sha(ROOT / rel) == value, rel
        if "scores" not in rec:
            continue
        split = rec["split"]
        n, m = PROTOCOL[split]
        assert rec["seed"] == 42 and rec["bank"] == anchors["bank_sha256"]
        assert rec["photos"] == m
        for role in ("sketch", "photo"):
            reference = rows[split][role]
            assert reference["rows_excluded"] == 0
            assert rec["coverage"][role]["count"] == reference["rows"]
            assert rec["coverage"][role]["path_sha256"] == reference["historical_order_sha256"]
        path = file.with_suffix(".npz")
        assert sha(path) == rec["npz_sha256"]
        with np.load(path, allow_pickle=False) as a:
            ix = a["query_index"]
            assert np.all(np.diff(ix) > 0) and ix.min() >= 0 and ix.max() < n
            if rec.get("phase") != "pilot":
                np.testing.assert_array_equal(ix, np.arange(n))
            else:
                assert len(ix) == 32 * len(rec["classes"])
            for k, values in rec["scores"].items():
                assert a[k].shape == (len(ix), 2) and np.isfinite(a[k]).all()
                np.testing.assert_allclose(100 * a[k].mean(0, dtype=float), values, atol=1e-7, rtol=0)
            if "eligible" in a.files:
                assert rec["eligible"] == int(a["eligible"].sum())
                for k, val in rec["eligible_map"].items():
                    np.testing.assert_allclose(100 * a[k][a["eligible"], 0].mean(dtype=float), val, rtol=0, atol=1e-7)
                    np.testing.assert_array_equal(a[k][~a["eligible"]], a["base"][~a["eligible"]])
            checked.add(file.stem)
    assert required <= checked, required - checked
    for split in SPLITS:
        base = read(RESULTS / f"canonical-{split}.json")
        new = read(RESULTS / f"reflection-{split}.json")
        assert base["decision"] == sha(lock) and base["commit"] == receipt["commit"]
        assert base["evaluator"] == ([200, 200] if split == "sketchy_2" else [0, 100])
        assert new["canonical"] == ["exchange/full", "carrier/lex"]
        if split == "tuberlin":
            assert new["commit"] == "174c7647e06f5559d0740551c8b9587f9da8cb11" and new["lock"] == sha(reflect)
        else:
            assert max(base["per_query_error"].values()) < 1e-6
        with np.load(RESULTS / f"canonical-{split}.npz") as a, np.load(RESULTS / f"reflection-{split}.npz") as b:
            np.testing.assert_array_equal(a["class_id"], b["class_id"])
            np.testing.assert_allclose(a["both/carrier/toward"], b["carrier/lex"], atol=1e-6, rtol=0)
            diff = (b["exchange/full"][:, 0].astype(float) - a["base"][:, 0]) * 100
            summary = paired(diff, a["class_id"])
            if split != "tuberlin":
                summary["without_windmill"] = float(diff[a["class_id"] != base["classes"].index("windmill")].mean())
                with np.load(RESULTS / f"factorial-{split}.npz") as blocks:
                    assert len(blocks.files) == 35 + 2
                    np.testing.assert_array_equal(blocks["class_id"], a["class_id"])
                    np.testing.assert_allclose(blocks["native/full"], a["base"], atol=1e-6, rtol=0)
                    np.testing.assert_allclose(blocks["both/full"], b["exchange/full"], atol=1e-6, rtol=0)
                    for test, original in (("sketch/B2", "native/B2"), ("photo/B2", "native/B2"),
                                           ("photo/full", "native/full"), ("both/full", "photo/full"),
                                           ("both/full", "both/point-kl"), ("both/full", "both/word-dual-kl"),
                                           ("both/full", "both/word-visual-kl"), ("both/full", "both/word-point")):
                        delta = 100 * (blocks[test][:, 0].astype(float) - blocks[original][:, 0])
                        print(split, test, original, paired(delta, a["class_id"]))
            print(split, new["scores"]["exchange/full"], summary)
    independent(anchors)
    print("Verified archives", len(checked), "and 3 pixel replays")


if __name__ == "__main__":
    check()
