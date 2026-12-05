"""Package original per-query arrays after checking both source hashes and official row order."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np


WORK = Path("/kaggle/working")
STUDIES = (("depiction-uncertainty", "readout-full"), ("depiction-uncertainty", "uncertainty-full"),
           ("depiction-uncertainty", "targets"), ("patch-cue-coupling", "full"),
           ("depiction-uncertainty", "revision-full"), ("depiction-uncertainty", "pairs-full"),
           ("redraw-noise-conditioning", "full"), ("redraw-noise-conditioning", "other-drawings"),
           ("redraw-noise-conditioning", "specificity"), ("depiction-cross-moments", "full"))
SPLITS = ("sketchy_1", "sketchy_2")


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def export(include_photo=False, include_density=False, include_completion=False):
    target = WORK / "depiction-uncertainty/results/export"
    target.mkdir(exist_ok=True)
    ref = WORK / "fixed-photo-reference-sbir/results-standard-rows"
    audit = read(ref / "original-rows-audit.json")
    anchors = read(ref / "anchors.json")
    assert anchors["rows"] == anchors["original"] == 4096 and anchors["rows_excluded"] == 0
    manifest, rows, extras, labels = {}, [], {}, {}
    packed_sources = set()
    studies = (*STUDIES, ("depiction-uncertainty", "photo-intervention")) if include_photo else STUDIES
    if include_density:
        studies = (*studies, ("depiction-cross-moments", "density-full"))
    filename = "evidence-complete.zip" if include_density else ("evidence-all.zip" if include_photo else "evidence.zip")
    if include_completion:
        studies = (*studies, ("semantic-photo-completion", "full"))
        filename = "evidence-final.zip"
    file = target / filename
    tmp = file.with_suffix(".partial")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
        for project, study in studies:
            root = WORK / project
            results = []
            for s in SPLITS:
                f = root / "results" / f"{study}-{s}.json"
                v = read(f)
                per = f.with_suffix(".npz")
                assert v["split"] == s and digest(per) == v["npz_sha256"]
                assert v["bank"] == anchors["bank_sha256"] and v["seed"] == 42
                for name, sha in v["sources"].items():
                    assert digest(root / name) == sha, (project, name)
                    entry = "source/" + project + "/" + name
                    if entry not in packed_sources:
                        archive.write(root / name, entry)
                        packed_sources.add(entry)
                for role, name in (("sketch", "queries"), ("photo", "photos")):
                    original = audit["splits"][s][role]
                    assert v[name] == original["rows"]
                    assert v["coverage"][role]["path_sha256"] == original["historical_order_sha256"]
                with np.load(per, allow_pickle=False) as arr:
                    assert np.array_equal(arr["query_index"], np.arange(v["queries"]))
                    if s in labels:
                        np.testing.assert_array_equal(arr["class_id"], labels[s])
                    labels[s] = arr["class_id"]
                    for name, expected in v.get("scores", {}).items():
                        assert arr[name].shape == (v["queries"], 2)
                        np.testing.assert_allclose(100 * arr[name].mean(0, dtype=np.float64), expected, atol=2e-6, rtol=0)
                    for name, expected in v.get("peer_scores", {}).items():
                        observed = arr["peer/" + name][arr["peer_valid"]].mean(0, dtype=np.float64)
                        np.testing.assert_allclose(observed, expected, atol=2e-7, rtol=0)
                    for name, expected in v.get("summary", {}).items():
                        observed = np.nanmean(arr[name], axis=0, dtype=np.float64)
                        np.testing.assert_allclose(observed, expected, atol=2e-7, rtol=0)
                    for name, expected in v.get("choice_diagnostics", {}).items():
                        observed = np.nanmean(arr["choice/" + name], axis=0, dtype=np.float64)
                        np.testing.assert_allclose(observed, expected, atol=2e-7, rtol=0)
                    for name, expected in v.get("gallery_contrasts", {}).items():
                        observed = np.nanmean(arr["gallery_contrast/" + name], axis=0, dtype=np.float64)
                        np.testing.assert_allclose(observed, expected, atol=2e-7, rtol=0)
                    for name, expected in v.get("photo_cosines", {}).items():
                        observed = arr["photo/" + name].mean(0, dtype=np.float64)
                        np.testing.assert_allclose(observed, expected, atol=2e-7, rtol=0)
                    for name, expected in v.get("scores_diagnostic", {}).items():
                        keep = arr["eligible"]
                        assert int(keep.sum()) == v["eligible"]
                        values = arr[name][keep]
                        if isinstance(expected, dict):
                            np.testing.assert_allclose([values.mean(dtype=np.float64), np.median(values), (values > 0).mean()],
                              [expected["mean_log_bayes_factor"], expected["median"], expected["positive_fraction"]], atol=2e-7, rtol=0)
                        else:
                            np.testing.assert_allclose(values.mean(dtype=np.float64), expected, atol=2e-7, rtol=0)
                key = project + "/" + f.stem
                manifest[key] = {"json_sha256": digest(f), "npz_sha256": digest(per), "sources": v["sources"],
                                 "hardware": v["hardware"], "queries": v["queries"], "photos": v["photos"]}
                extras[key] = {k: v[k] for k in ("peer_scores", "peer_paired_95ci", "peer_eligible", "summary",
                              "source_joined", "redraw_eligible", "paired_95ci", "patch_mass_medians", "replay", "scores_diagnostic",
                              "difference_of_cross_terms_95ci", "choice_diagnostics", "eligible", "gallery_contrasts",
                              "choices", "primary", "median_cosines", "photo_cosines") if k in v}
                archive.write(f, key + ".json")
                archive.write(per, key + ".npz", compress_type=ZIP_STORED)
                results.append(v)
            a, b = results
            assert a["sources"] == b["sources"] and a.get("scores", {}).keys() == b.get("scores", {}).keys()
            for name, x in a.get("scores", {}).items():
                y = b["scores"][name]
                uses_privileged = study == "photo-intervention" and name not in ("original_words/query", "visual_only/query")
                rows.append({"project": project, "study": study, "arm": name, "diagnostic_only": int(uses_privileged), "ext1_map": x[0],
                             "ext1_p100": x[1], "ext2_map200": y[0], "ext2_p200": y[1],
                             "mean_map": (x[0] + y[0]) / 2, "meets_both": int(not uses_privileged and min(x[0], y[0]) >= 75)})
        report = io.StringIO()
        writer = csv.DictWriter(report, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        archive.writestr("comparison.csv", report.getvalue())
        archive.writestr("audit.json", json.dumps({"studies": len(studies), "retrieval_rows": len(rows),
                         "bank": anchors["bank_sha256"], "manifest": manifest, "official_rows": audit}, indent=2))
        archive.writestr("diagnostics.json", json.dumps(extras, indent=2))
        for project in {p for p, _ in studies}:
            for f in sorted((WORK / project / "results").glob("*.json")):
                if "pilot-" in f.name or "shortlist" in f.name:
                    archive.write(f, project + "/" + f.name)
        for f in sorted((WORK / "patch-cue-coupling/patch-values").glob("worker-*.json")):
            archive.write(f, "patch-cue-coupling/patch-values/" + f.name)
        for f in sorted((WORK / "depiction-cross-moments/moments").glob("worker-*.json")):
            archive.write(f, "depiction-cross-moments/moments/" + f.name)
    tmp.replace(file)
    print(json.dumps({"bytes": file.stat().st_size, "sha256": digest(file), "studies": len(studies), "rows": len(rows)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-photo", action="store_true")
    parser.add_argument("--include-density", action="store_true")
    parser.add_argument("--include-completion", action="store_true")
    args = parser.parse_args()
    export(args.include_photo, args.include_density, args.include_completion)
