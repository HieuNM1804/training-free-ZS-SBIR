"""Audit paired full-Sketchy results against original manifests and KD-SBIR query metrics."""

import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from experiments.fixed_photo_reference import bank


SPLITS = ("sketchy_1", "sketchy_2")
PROJECTS = {
    "latent-evidence-sbir": "results",
    "attention-contrast-sbir": "results",
    "foreground-support-sbir": "results",
    "fixed-photo-reference-sbir": "results-standard-rows",
    "direct-patch-correspondence": "results",
    "dense-object-readout": "results",
    "text-conditioned-visual-response": "results",
}
SPOTLIGHT = {
    ("latent-evidence-sbir", "likelihood"): ["baseline1", "patch", "previous", "pixel_probability_only", "pixel_factor"],
    ("fixed-photo-reference-sbir", "calibrated-small"): ["equal_words", "joint_signed_sqrt", "matched_diagonal"],
    ("fixed-photo-reference-sbir", "analogy-small"): ["white_b1", "white_image", "white_dual_public_words"],
    ("fixed-photo-reference-sbir", ""): ["centered_image_b1", "prior_joint"],
    ("direct-patch-correspondence", ""): [],
    ("dense-object-readout", ""): [],
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def shortlisted(folder, prefix):
    if folder.parent.name == "latent-evidence-sbir" and not prefix:
        return set(read(folder / "lock.json")["ranking_on_two_sketchy"])
    lock = folder / ((prefix + "-" if prefix else "") + "shortlist.json")
    data = read(lock)
    return set(data["candidates"] if "candidates" in data else data["full_candidates"])


def bootstrap(a, b, clusters):
    # Resample classes together, then retain every query in each sampled class.
    strata, inverse = np.unique(clusters, return_inverse=True)
    count = np.bincount(inverse)
    sums = np.bincount(inverse, weights=(a[:, 0].astype(float)-b[:, 0])*100)
    sampled = np.random.default_rng(42).integers(len(strata), size=(5000,len(strata)))
    lo, hi = np.quantile(sums[sampled].sum(1)/count[sampled].sum(1), [.025,.975])
    return [float(lo),float(hi)]


def main():
    audit = read(bank.DEST / "original-rows-audit.json")
    refs = {read(bank.DEST / f)["bank_sha256"]: read(bank.DEST / f)["rows"]
            for f in ("anchors.json", "larger-anchors.json", "broad-anchors.json")}
    assert sorted(refs.values()) == [4096, 22398, 53150]
    rows, sources, evidence, classes, arrays, cis, matched = [], {}, {}, {}, {}, {}, {}
    full_pairs = 0
    for project, subfolder in PROJECTS.items():
        folder = bank.ROOT.parent / project / subfolder
        for first in sorted(folder.glob("*full-sketchy_1.json")):
            if first.name.startswith("thin-"):
                continue
            paths = [first, first.with_name(first.name.replace(SPLITS[0], SPLITS[1]))]
            if not paths[1].is_file():
                continue
            pair = [read(p) for p in paths]
            prefix = first.name.removesuffix("full-sketchy_1.json").rstrip("-")
            experiment = project + "/" + (prefix or "global")
            promoted = shortlisted(folder, prefix)
            assert pair[0]["sources"] == pair[1]["sources"] and pair[0]["scores"].keys() == pair[1]["scores"].keys()
            assert pair[0].get("bank") == pair[1].get("bank")
            for source, digest in pair[0]["sources"].items():
                src = folder.parent / source
                assert src.is_file() and sha(src) == digest, (experiment, source)
            sources[experiment] = pair[0]["sources"]
            for s, data, path in zip(SPLITS, pair, paths, strict=True):
                assert data["phase"] == "full" and data["split"] == s
                for role, field in (("photo", "photos"), ("sketch", "queries")):
                    expected = audit["splits"][s][role]
                    assert data[field] == expected["rows"] and expected["rows_excluded"] == 0
                    assert data["coverage"][role]["path_sha256"] == expected["historical_order_sha256"]
                if "anchors" in data:
                    assert refs[data["bank"]] == data["anchors"]
                per_query = path.with_suffix(".npz")
                assert sha(per_query) == data["npz_sha256"]
                evidence[experiment+"/"+s] = {"result_sha256": sha(path), "per_query_sha256": sha(per_query),
                    "hardware": data["hardware"], "anchors": data.get("anchors", 0), "bank_sha256": data.get("bank")}
                with np.load(per_query, allow_pickle=False) as arr:
                    assert np.array_equal(arr["query_index"], np.arange(data["queries"]))
                    ids = arr["class_id"]
                    if s in classes:
                        assert np.array_equal(ids, classes[s])
                    classes[s] = ids
                    focus = SPOTLIGHT.get((project,prefix), [])
                    if project in ("direct-patch-correspondence","dense-object-readout","text-conditioned-visual-response") or prefix.startswith(("neighbours-","prototypes-")):
                        focus = sorted(promoted)
                    if prefix=="b1sweep":
                        choice=read(folder/"b1sweep-shortlist.json")["pilot_winner_by_family"]
                        focus=sorted(set(choice.values()) | {n.replace(n.split("/")[0]+"/","text/",1) for n in choice.values()})
                    for name, score in data["scores"].items():
                        v = arr[name]
                        assert v.shape == (data["queries"],2) and np.isfinite(v).all()
                        assert np.max(np.abs(v.mean(0,dtype=np.float64)*100-score)) < 2e-6
                        if name in focus:
                            key = experiment+"/"+s+"/"+name
                            arrays[key] = v
                            cis[key] = bootstrap(v, arr["baseline1"], ids)
                            if prefix=="b1sweep":
                                counterpart="text/"+name.split("/",1)[1]
                                matched[key]={"b1":counterpart,
                                    "delta_pp":float((v[:,0].astype(float)-arr[counterpart][:,0]).mean()*100),
                                    "class_bootstrap95_pp":bootstrap(v,arr[counterpart],ids)}
            full_pairs += 1
            for name in pair[0]["scores"]:
                a,b = (p["scores"][name] for p in pair)
                rows.append({"experiment":experiment, "method":name, "shortlisted":int(name in promoted),
                    "reference_rows_in_run":pair[0].get("anchors",0),"ext1_map":a[0],"ext1_p100":a[1],
                    "ext2_map200":b[0],"ext2_p200":b[1],"mean_map":(a[0]+b[0])/2,
                    "both_at_least_75":int(min(a[0],b[0]) >= 75)})
    assert full_pairs >= 12
    rows.sort(key=lambda r:(-r["mean_map"], r["experiment"], r["method"]))
    table = io.StringIO()
    writer = csv.DictWriter(table,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    tuning=io.StringIO()
    tuning_fields=["k","beta","arm","ext1_map","ext2_map200","mean_map","gain_vs_matched_b1_ext1","gain_vs_matched_b1_ext2"]
    tune_writer=csv.DictWriter(tuning,fieldnames=tuning_fields,lineterminator="\n")
    tune_writer.writeheader()
    sweep={r["method"]:r for r in rows if r["experiment"]=="fixed-photo-reference-sbir/b1sweep" and "/k" in r["method"]}
    for name in sorted(sweep):
        item=sweep[name]
        arm,k,beta=name.split("/")
        control=sweep["text/"+k+"/"+beta]
        tune_writer.writerow({"k":int(k[1:]),"beta":int(beta[4:]),"arm":arm,
            **{x:item[x] for x in ("ext1_map","ext2_map200","mean_map")},
            "gain_vs_matched_b1_ext1":item["ext1_map"]-control["ext1_map"],
            "gain_vs_matched_b1_ext2":item["ext2_map200"]-control["ext2_map200"]})
    diagnostics={}
    d=bank.ROOT.parent/"text-conditioned-visual-response"/"results"
    for path in sorted(d.glob("matched-*.json")):
        record=read(path)
        for source,h in record["sources"].items():
            assert sha(d.parent/source)==h
        assert record["split"] in SPLITS
        for role,count_key in (("photo","photos"),("sketch","queries")):
            expected=audit["splits"][record["split"]][role]
            assert record[count_key]==expected["rows"] and record["coverage"][role]["path_sha256"]==expected["historical_order_sha256"]
        assert record["bank"] in refs and sha(path.with_suffix(".npz"))==record["npz_sha256"]
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as m:
            assert np.array_equal(m["query_index"],np.arange(record["queries"]))
            for key,vals in record["scores"].items():
                assert np.max(np.abs(m[key].mean(0,dtype=np.float64)*100-vals))<2e-6
        diagnostics[path.stem]=record
    metadata = {"seed":42,"full_study_pairs":full_pairs,"all_rows":len(rows),"sources":sources,"evidence":evidence,
        "class_cluster_bootstrap_95_delta_map_from_b1":cis,"paired_gain_over_same_k_beta_b1":matched,
        "official_splits":audit["splits"],
        "fixed_bank_sha256":refs,"threshold":"75 unrounded percent per split; TU held out during search"}
    directory = bank.DEST / "export"
    directory.mkdir(exist_ok=True)
    package = directory / "evidence.zip"
    blob = io.BytesIO()
    np.savez_compressed(blob, **arrays, **{"class_id/"+s:v for s,v in classes.items()})
    with ZipFile(package.with_suffix(".tmp"), "w", compression=ZIP_DEFLATED) as z:
        z.writestr("ablation.csv", table.getvalue())
        if sweep:z.writestr("tuning.csv",tuning.getvalue())
        if diagnostics:z.writestr("matched-angles.json",json.dumps(diagnostics,indent=2)+"\n")
        z.writestr("audit.json", json.dumps(metadata, indent=2)+"\n")
        z.writestr("per-query.npz",blob.getvalue())
        gap_file=bank.DEST/"query-gaps.json"
        if gap_file.exists():
            z.write(gap_file,"query-gaps.json")
        for project, subfolder in PROJECTS.items():
            folder = bank.ROOT.parent / project / subfolder
            for file in sorted(folder.glob("*.json")):
                if any(key in file.name for key in ("pilot-", "full-", "shortlist", "original-rows-audit", "lock.json")):
                    if not file.name.startswith("thin-"):
                        z.write(file,project+"/"+file.name)
    package.with_suffix(".tmp").replace(package)
    print(json.dumps({"bytes":package.stat().st_size,"sha256":sha(package),"full_pairs":full_pairs,
        "rows":len(rows),"top_shortlisted":[r for r in rows if r["shortlisted"]][:4]}),flush=True)


if __name__ == "__main__":
    main()
