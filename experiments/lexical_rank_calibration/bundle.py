"""Audit the official row order, every per-query metric, and the executed source of each study."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np


WORK = Path("/kaggle/working")
MAIN = "lexical-rank-calibration"
SPLITS = ("sketchy_1", "sketchy_2")
CORE = [(MAIN, s) for s in ("intervention", "full", "transport-full", "b1-full", "factorial", "block")]


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def export(include_precision, include_heads, include_witness):
    dest = WORK / MAIN / "results/export"
    dest.mkdir(exist_ok=True)
    studies = CORE + [("shared-noun-races", "full")]
    if include_precision:
        studies.append(("reference-cue-precision", "full"))
    if include_heads:
        studies.append((MAIN, "head-pilot"))
    if include_witness:
        studies.append(("distinct-b1-witness", "full"))
    target = dest / ("combined-evidence.zip" if include_witness else "head-evidence.zip" if include_heads else "evidence.zip")
    temp = target.with_suffix(".partial")
    audit = read(WORK / "fixed-photo-reference-sbir/results-standard-rows/original-rows-audit.json")
    bank = read(WORK / "fixed-photo-reference-sbir/results-standard-rows/anchors.json")
    rows, manifest, diagnostics = [], {}, {}
    source_entries = set()
    with ZipFile(temp, "w", ZIP_DEFLATED) as z:
        for project, stem in studies:
            root = WORK / project
            records = []
            for split in SPLITS:
                f = root / "results" / f"{stem}-{split}.json"
                n = f.with_suffix(".npz")
                v = read(f)
                assert v["seed"] == 42 and v["bank"] == bank["bank_sha256"] and bank["rows"] == bank["original"] == 4096
                assert sha(n) == v["npz_sha256"]
                for k, code in v["sources"].items():
                    p = root / k
                    assert sha(p) == code, (p, code)
                    entry = "source/" + project + "/" + k
                    if entry not in source_entries:
                        z.write(p, entry)
                        source_entries.add(entry)
                for role in ("sketch", "photo"):
                    expected = audit["splits"][split][role]
                    assert v["coverage"][role]["path_sha256"] == expected["historical_order_sha256"]
                    if role == "photo" or stem != "head-pilot":
                        assert v["queries" if role == "sketch" else "photos"] == expected["rows"]
                with np.load(n, allow_pickle=False) as a:
                    if stem != "head-pilot":
                        np.testing.assert_array_equal(a["query_index"], np.arange(v["queries"]))
                    else:
                        assert np.all(a["query_index"][1:] > a["query_index"][:-1])
                    for name, expected in v["scores"].items():
                        assert a[name].shape == (v["queries"], 2)
                        np.testing.assert_allclose(100 * a[name].mean(0, dtype=np.float64), expected, atol=2e-6, rtol=0)
                    if stem == "intervention":
                        for group, by in v["top_coverage"].items():
                            r = a["donor_top_rank/" + group]
                            for k, val in by.items():
                                np.testing.assert_allclose((r <= int(k)).mean(), val, atol=1e-7)
                    if stem == "block":
                        for tag, by in v["source_top_recovery"].items():
                            r = a["source_rank/" + tag]
                            for k, val in by.items():
                                np.testing.assert_allclose((r <= int(k)).mean(), val, atol=2e-7)
                key = project + "/" + f.stem
                z.write(f, key + ".json")
                z.write(n, key + ".npz", compress_type=ZIP_STORED)
                manifest[key] = {"sources": v["sources"], "json_sha256": sha(f), "npz_sha256": sha(n),
                                 "queries": v["queries"], "photos": v["photos"], "hardware": v["hardware"]}
                diagnostics[key] = {k: v[k] for k in ("paired_95ci", "top_coverage", "source_top_recovery", "primary",
                                  "diagnostics", "mean_weights", "identity_transport_error", "photo_replay_error",
                                  "closed_form_error", "head_reconstruction_max_error", "multiple_sources",
                                  "privileged_groups", "head_replay_error", "explicit_contraction_max_error") if k in v}
                records.append(v)
            first, second = records
            assert first["sources"] == second["sources"] and first["scores"].keys() == second["scores"].keys()
            for name, a in first["scores"].items():
                b = second["scores"][name]
                priv = (stem == "intervention" and name != "observed") or name.split("/")[0] in first.get("privileged_groups", [])
                rows.append({"project": project, "study": stem, "arm": name, "diagnostic_only": int(priv),
                    "pilot_only": int(stem == "head-pilot"), "ext1_map": a[0], "ext1_p100": a[1],
                    "ext2_map200": b[0], "ext2_p200": b[1], "mean_map": (a[0] + b[0]) / 2,
                    "meets_both_full": int(not priv and stem != "head-pilot" and min(a[0], b[0]) >= 75)})
        for project in {x[0] for x in studies}:
            d = WORK / project / "results"
            for f in sorted(d.glob("*.json")):
                if "shortlist" in f.name or ("pilot-" in f.name and not f.name.startswith("head-pilot")):
                    z.write(f, "selection/" + project + "/" + f.name)
        if include_witness:
            root = WORK / "distinct-b1-witness"
            d = root / "results"
            decision = d / "decision.json"
            report = {"decision": read(decision), "decision_sha256": sha(decision), "splits": {}}
            z.write(decision, "canonical/decision.json")
            for split in SPLITS:
                f = d / f"canonical-{split}.json"
                n = f.with_suffix(".npz")
                record = read(f)
                assert record["decision_sha256"] == sha(decision) and record["npz_sha256"] == sha(n)
                assert max(record["per_query_errors"].values()) < 1e-6
                for name, expected in record["sources"].items():
                    assert sha(root / name) == expected
                    entry = "source/distinct-b1-witness/" + name
                    if entry not in source_entries:
                        z.write(root / name, entry)
                        source_entries.add(entry)
                with np.load(n, allow_pickle=False) as arr:
                    for key, expected in record["scores"].items():
                        np.testing.assert_allclose(100*arr[key].mean(0,dtype=np.float64), expected, rtol=0, atol=2e-6)
                report["splits"][split] = record
                z.write(n, "canonical/" + n.name, compress_type=ZIP_STORED)
                z.write(f, "canonical/" + f.name)
            z.writestr("canonical.json", json.dumps(report, indent=2))
        store = io.StringIO()
        writer = csv.DictWriter(store, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        z.writestr("comparison.csv", store.getvalue())
        z.writestr("audit.json", json.dumps({"studies": len(studies), "retrieval_rows": len(rows), "manifest": manifest,
                       "bank": bank["bank_sha256"], "official_rows": audit, "reference_rows": bank["rows"],
                       "reference_rows_with_test_identical_bytes": bank["reference_rows_with_test_identical_bytes"]}, indent=2))
        z.writestr("diagnostics.json", json.dumps(diagnostics, indent=2))
        z.write(Path(__file__), "source/" + MAIN + "/experiments/lexical_rank_calibration/bundle.py")
    temp.replace(target)
    print(json.dumps({"bytes": target.stat().st_size, "sha256": sha(target), "studies": len(studies), "rows": len(rows)}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--include-precision", action="store_true")
    cli.add_argument("--include-heads", action="store_true")
    cli.add_argument("--include-witness", action="store_true")
    args = cli.parse_args()
    export(args.include_precision, args.include_heads, args.include_witness)
