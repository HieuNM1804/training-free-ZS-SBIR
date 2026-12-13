"""Measure top-k total failure, turnover, and the AP cost of retaining missing evidence."""

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, paired, read, sha


FOLDER = ROOT / "docs/results/lexical-miss-channel/results"
LOCAL = ROOT / "docs/results/local-lexical-agreement/results"


def archive(f, split, info, field="npz_sha256"):
    r = read(f)
    assert r["split"] == split and r["coverage"] == info["coverage"] and r["seed"] == 42
    assert r[field] == sha(f.with_suffix(".npz"))
    for rel, value in r["sources"].items():
        assert sha(ROOT / rel) == value, rel
    with np.load(f.with_suffix(".npz")) as data:
        tab = {key: data[key] for key in data.files}
    np.testing.assert_array_equal(tab["query_index"], np.arange(PROTOCOL[split][0]))
    for k, val in r.get("scores", {}).items():
        np.testing.assert_allclose(100 * tab[k].mean(0, dtype=float), val, atol=1e-7, rtol=0)
    return r, tab


def comparison(x, y, labels, tag):
    miss, prior = x[:, 1] == 0, y[:, 1] == 0
    delta = paired(100 * (x[:, 0].astype(float) - y[:, 0]), labels)
    gap = paired(100 * (miss.astype(float) - prior.astype(float)), labels)
    print(tag, "AP", round(delta["mean"], 5), np.round(delta["class_ci"], 4),
          "zero hits", int(prior.sum()), int(miss.sum()), "new", int((miss & ~prior).sum()),
          "recovered", int((prior & ~miss).sum()), round(gap["mean"], 5), np.round(gap["class_ci"], 4))


def check():
    for split in SPLITS:
        print(split)
        prev_path = LOCAL / f"comparison-{split}.json"
        hist, old = archive(prev_path, split, read(prev_path))
        strict, raw = archive(LOCAL / f"strict-{split}.json", split, hist)
        assert strict["reference"] == sha(prev_path)
        codes = old["class_id"]
        np.testing.assert_array_equal(codes, raw["class_id"])
        for key in ("raw-word-times-B1", "control", "agree_first_before"):
            comparison(old[key], raw["B1-601"], codes, key)
        if split == "tuberlin":
            continue
        info, current = archive(FOLDER / f"miss-{split}.json", split, hist)
        test, control = archive(FOLDER / f"assignment-{split}.json", split, hist)
        for r, a in ((info, current), (test, control)):
            assert r["bank"] == read(LOCAL / f"local-full-{split}.json")["bank"]
            assert r["error"] < 1e-5 and (r["queries"], r["photos"]) == PROTOCOL[split]
            np.testing.assert_array_equal(a["class_id"], codes)
        for key in info["scores"]:
            assert int((current[key][:, 1] == 0).sum()) == info["misses"][key]
        np.testing.assert_allclose(current["support"], control["support_actual"], atol=1e-6, rtol=0)
        assert (current["support"] <= current["pooled_support"] + 1e-6).all()
        for value in ("actual", "average"):
            assert (control["support_" + value] <= control["support_best"] + 1e-6).all()
            assert (control["support_" + value] >= control["support_worst"] - 1e-6).all()
        print("mean support", {k: round(float(v.mean()), 5) for k, v in control.items() if k.startswith("support_")})
        print("normalization replay (pp)", 100 * (current["accepted"].astype(float) - old["agree_first_before"]).mean(0))
        for key in ("accepted", "global", "half", "complementary", "arithmetic", "best", "average", "worst"):
            alternative = current[key] if key in current else control[key]
            comparison(current["retained"], alternative, codes, "retained vs " + key)
        comparison(current["retained"], raw["B1-601"], codes, "retained vs strict B1")


if __name__ == "__main__":
    check()
