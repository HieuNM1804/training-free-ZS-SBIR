"""Check the published aggregates and run manifests without images or a GPU."""
from pathlib import Path
import hashlib
import json
import math

FOLDER = Path(__file__).resolve().parent
JOBS = ("gallery_fp ce_cache ce_native ce_language ce_base ce_support ce_agreement "
        "ce_minimal ce_constrained ce_rivals ce_retract ce_decision ce_rivaleval "
        "ce_rivalkd ce_locality ce_budget ce_pairauc ce_transfer ce_source ce_precision "
        "ce_reference ce_directmean ce_purity").split()


def read(name):
    return json.loads((FOLDER / (name + ".json")).read_text(encoding="utf-8-sig"))


def same(x, y, tolerance=1e-5):
    assert math.isclose(x, y, abs_tol=tolerance, rel_tol=0), (x, y)


def manifests():
    checked = {}
    for job in JOBS:
        info = read(job)
        assert info["tag"] == job
        for key, folder in [("files", FOLDER), ("base", FOLDER.parent / "ab_src")]:
            for filename, sha in info[key].items():
                path = folder / filename
                if path not in checked:
                    data = path.read_text(encoding="utf-8-sig").encode()
                    checked[path] = hashlib.sha256(data).hexdigest()
                    if path.suffix == ".py":
                        compile(data, str(path), "exec")
                assert checked[path] == sha, filename
    print("Manifests verified", len(JOBS), "source files verified", len(checked))
    hashes = read("ce_run_hashes")
    jobs = JOBS[JOBS.index("ce_rivals"):]
    assert set(hashes) == set(jobs)
    for tag in jobs:
        for j in "12":
            name = f"{tag}_{j}"
            raw = json.dumps(read(name), allow_nan=False).encode()
            assert hashlib.sha256(raw).hexdigest() == hashes[tag][name + ".json"], name
    print("Original report hashes verified", 2 * len(jobs))


def audit(j):
    def result(job):
        return read(f"ce_{job}_{j}")

    n = result("retract")["sketches"]
    ev, kd = result("rivaleval"), result("rivalkd")
    full, held = ev["full"], ev["held"]
    assert n == kd["n"] == {"1": 14179, "2": 12694}[j]
    assert max(kd["max_diff"]) < 1e-3
    assert len(ev["rules"]) == 18
    for x, y in zip(kd["kd"], full["real"]):
        same(x, y)
    for x, y in zip(full["base"], result("minimal")["qg"]):
        same(x, y)
    for panel in ["full", "ab", "ba"]:
        meta = result("decision")[panel]
        loc = result("locality")[panel]
        rival = result("rivals")[panel]
        b = result("budget")[panel]
        auc = result("pairauc")[panel]
        assert b["n"] == loc["n"] == n
        assert meta["pairs"] == rival["totals"][2]
        assert meta["reversed"] == loc["counts"][0]
        assert auc["all"]["n"] == b["all"]["mixed"]
        assert auc["reversed"]["n"] == b["reversed"]["mixed"] == loc["counts"][5]
        if panel == "full":
            base, after = full["base"][0], full["real"][0]
            fixed, harm, count = full["counts"]
            assert kd["true_switches"] == count
            assert kd["eligible_good_bad"][0] == b["reversed"]["independent"]
            same(full["hit_delta"][0], full["real"][2] - full["base"][2])
            double = result("pairauc")["miss_both"]
            assert double["n"] == b["zero"] - b["all"]["can_recover_zero"]
            same(double["best_vs_mix"][0], double["means"][4] - double["means"][5])
        else:
            base, after, fixed, harm, count = ev[panel]
        same(rival["means"][0], base)
        assert b["real"]["independent"] == fixed and loc["counts"][1] == count
        same(b["real"]["ap"][0] - b["real"]["ap"][1], after - base)
        actual, expected, oracle = loc["actual_expected_oracle"]
        same(actual, (fixed - harm) * 100 / (n * b["k"]))
        same(oracle - actual, loc["room_at_fixed_count"][0])
        same(actual - expected, loc["over_random"][0])
        for key in ["all", "reversed", "real"]:
            line = b[key]
            same(line["share"], line["joint"] / line["independent"])
            same(line["diff_pp"], (line["independent"] - line["joint"]) * 100 / (n * b["k"]))
    for i, field in enumerate(["base", "real"]):
        same(held[field][0], (ev["ab"][i] + ev["ba"][i]) / 2)
    for row in (full, held):
        assert row["delta"][2] < 1
        same(row["real"][0] - row["base"][0], row["delta"][0])
        d = dict(zip(ev["rules"], row["ap"]))
        for key in ("fp", "native", "mean", "shuffle", "flip", "mix"):
            names = ["same_" + key] if key != "mix" else ["same_mix" + str(i) for i in (42, 43, 44)]
            same(d["real"] - sum(d[name] for name in names) / len(names), row["vs_" + key][0], 2e-5)
    a, s = result("transfer"), result("source")
    precision = result("precision")
    reference, direct = result("reference"), result("directmean")
    purity = result("purity")
    assert precision["same_scores_max_ap"] < 5e-5
    for panel in ("ab", "ba"):
        assert precision["rankings"] == s[panel]["ap_checks"]
        same(precision["separate_gemm_max_ap"], s[panel]["max_cpu_error"], 1e-7)
        assert purity[panel]["m"] == reference[panel]["m"]
        for key in ("source", "both", "all"):
            v = s[panel][key]
            for stat, left, right in [("retain_fp", 2, 1), ("extra_12", 3, 2),
                                      ("extra_49", 4, 3), ("extra_real", 4, 5)]:
                same(v["ap"][left] - v["ap"][right], v[stat][0], 2e-5)
        for key in ("source", "all"):
            audit_ref = reference[panel][key]
            compare = direct[panel][key]
            assert audit_ref["n"] == compare["n"] == s[panel][key]["n"]
            curves = purity[panel][key]
            assert curves["n"] == compare["n"]
            same(curves["fp"], s[panel][key]["ap"][0])
            if key == "all":
                same(curves["qg"], ev[panel][0])
            for pct in ["0", "25", "50", "75", "100", "natural"]:
                patch, center, dfp, dc, dqg = curves[pct]
                for a0, b0 in [(curves["fp"], dfp), (center, dc), (curves["qg"], dqg)]:
                    same(patch - a0, b0[0])
            for pct, grp in [("natural", "old"), ("0", "wrong"), ("100", "true")]:
                for col, label in enumerate(["patch", "centroid"]):
                    same(curves[pct][col], compare[grp][label], .01)
            base, start, pos, neg, ceiling, percent = audit_ref["averages"]
            assert 0 <= percent <= 100
            same(base, s[panel][key]["ap"][1], .01)
            for stat, expected in [("vs_start", pos - start), ("vs_wrong", pos - neg),
                                   ("delta_ceiling", ceiling - start),
                                   ("above_half", pos - start - .5 * (ceiling - start))]:
                same(audit_ref[stat][0], expected, 2e-5)
            same(audit_ref["fraction"], (pos - start) / (ceiling - start))
            for method, expected in zip(("old", "true", "wrong"), (start, pos, neg)):
                v = compare[method]
                same(v["patch"], expected, .01)
                same(v["patch"] - v["centroid"], v["patch_minus_centroid"][0])
    for key, name in [("all", "all"), ("miss_both", "both")]:
        g = a[key]
        assert g["n"] == (n if key == "all" else result("pairauc")[key]["n"])
        for i, panel in enumerate(["ab", "ba"]):
            v = s[panel][name]
            assert v["n"] == g["n"] and s[panel]["max_cpu_error"] < 0.05
            for left, right in [(0, 0), (1, 1), (2, 3), (3, 4)]:
                same(g["real_ab_ba"][i][left], v["ap"][right])
            same(g["mixed_ab_ba"][i][3], v["ap"][5])
        same(g["average"][3] - g["average"][2], g["vs_12"][0], 2e-5)
        same(g["average"][3] - sum(v[3] for v in g["mixed_ab_ba"]) / 2, g["vs_mix"][0], 2e-5)
    print("Split", j, "queries", n, "full and held mAP deltas", full["delta"][0], held["delta"][0])


if __name__ == "__main__":
    manifests()
    for split in "12":
        audit(split)
