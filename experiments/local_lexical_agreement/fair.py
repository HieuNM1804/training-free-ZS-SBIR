"""Pair the selected local method with historical B1 at fixed support and temperature."""

import csv
import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, RESULTS, SPLITS, paired, read, sha
from experiments.local_lexical_agreement.verify import PRIMARY, file


def check():
    records = ROOT / "docs/results"
    with (records / "baseline1-image-image-75/tuning.csv").open(encoding="utf-8-sig") as rows:
        selected = max((r for r in csv.DictReader(rows) if r["arm"] == "text"), key=lambda r: float(r["mean_map"]))
    assert (int(selected["k"]), int(selected["beta"])) == (601, 30)
    historical = read(records / "beta30-text-baseline-v1/summary.json")["results"]
    averages = []
    for split in SPLITS:
        path = file("comparison", split)
        rec = read(path)
        old = next(row for row in historical if row["split"] == split)
        assert rec["coverage"] == old["coverage"] and rec["reference"] == sha(file("local-full", split))
        assert not rec["anchors_used_by_baselines"] and rec["k"] == [8, 601] and rec["beta"] == 30
        assert rec["npz_sha256"] == sha(path.with_suffix(".npz"))
        assert rec["canonical"] == ["B1-8", "B1-601", "raw-word", "raw-word-times-B1", PRIMARY, "control"]
        assert (rec["queries"], rec["photos"]) == PROTOCOL[split]
        for rel, value in rec["sources"].items():
            assert sha(ROOT / rel) == value, rel
        for k, result in rec["scores"].items():
            print(split, k, *np.round(result, 5))
        strict = file("strict", split)
        audit = read(strict)
        assert audit["reference"] == sha(path) and audit["npz_sha256"] == sha(strict.with_suffix(".npz"))
        assert audit["coverage"] == rec["coverage"] and audit["metric"] == [old["map_k"], old["p_k"]]
        for rel, value in audit["sources"].items():
            assert sha(ROOT / rel) == value, rel
        # Report deviations from the historical aggregate rather than assuming that two
        # independent encodings on different hardware give bit-identical cutoff rankings.
        historical_delta = np.array(audit["results"]["B1-8"]["scores"]) - 100 * np.array([old["mAP"], old["precision"]])
        print("Elementwise cosine vs legacy B1-8", historical_delta)
        if split != "tuberlin":
            tag = "ext1_map" if split == "sketchy_1" else "ext2_map200"
            np.testing.assert_allclose(float(selected[tag]), rec["scores"]["B1-601"][0], atol=1e-5, rtol=0)
        with np.load(path.with_suffix(".npz")) as y, np.load(file("local-full", split).with_suffix(".npz")) as x:
            for key in ("class_id", "query_index", PRIMARY, "control"):
                np.testing.assert_array_equal(x[key], y[key])
            np.testing.assert_array_equal(y["query_index"], np.arange(rec["queries"]))
            for k, pair in rec["scores"].items():
                result = y[k].astype(float)
                assert result.shape == (rec["queries"], 2) and np.isfinite(result).all()
                np.testing.assert_allclose(result.mean(0) * 100, pair, rtol=0, atol=1e-7)
                if k != PRIMARY:
                    gain = paired(100 * (y[PRIMARY][:, 0].astype(float) - result[:, 0]), y["class_id"])
                    np.testing.assert_allclose(gain["class_ci"], rec["paired_ci"][k])
                    if k in ("B1-601", "raw-word-times-B1"):
                        print("Change vs", k, gain)
            if split != "tuberlin":
                with np.load(RESULTS / f"factorial-{split}.npz") as old_scores:
                    for k in ("B1-8", "B1-601"):
                        np.testing.assert_allclose(old_scores["native/" + k], y[k], rtol=0, atol=1e-6)
            with np.load(strict.with_suffix(".npz")) as direct:
                for key in ("class_id", "query_index"):
                    np.testing.assert_array_equal(direct[key], y[key])
                for k in ("B1-8", "B1-601"):
                    report = audit["results"][k]
                    raw = direct[k].astype(float)
                    dev = raw - y[k]
                    assert raw.shape == (rec["queries"], 2) and np.isfinite(raw).all()
                    np.testing.assert_allclose(100 * raw.mean(0), report["scores"], rtol=0, atol=1e-8)
                    np.testing.assert_allclose(100 * dev.mean(0), report["score_delta_pp"], rtol=0, atol=1e-8)
                    np.testing.assert_array_equal((dev != 0).sum(0), report["changed_queries"])
                    np.testing.assert_allclose(np.abs(dev).max(0), report["max_change"])
                    gain = paired(100 * (y[PRIMARY][:, 0].astype(float) - raw[:, 0]), y["class_id"])
                    np.testing.assert_allclose(gain["class_ci"], report["paired_ci"])
                    if k == "B1-601":
                        print("Strict B1", report["scores"], gain)
        averages.append([audit["results"][k]["scores"][0] if k.startswith("B1-") else rec["scores"][k][0]
                         for k in rec["canonical"]])
    print("Descriptive unweighted means across the three protocols", np.mean(averages, axis=0))


if __name__ == "__main__":
    check()
