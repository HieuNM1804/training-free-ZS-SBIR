"""Recompute reported means from saved full-query evidence and package only completed split pairs."""

import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile

import numpy as np


WORK=Path("/kaggle/working")
SPLITS=("sketchy_1","sketchy_2")
PROJECTS=("text-bottleneck-fibers","patch-context-transport","query-cue-dependence","patch-evidence-cancellation")


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def needs_peer_data(kind, arm):
    if kind == "crossover":
        return arm.startswith(("instance_", "class_", "other_class_"))
    if kind == "error-localization":
        return arm.endswith(("_loo", "_peer"))
    return False


def main():
    target=WORK/"query-cue-dependence/results/export"
    target.mkdir(exist_ok=True)
    audit=read(WORK/"fixed-photo-reference-sbir/results-standard-rows/original-rows-audit.json")
    bank=read(WORK/"fixed-photo-reference-sbir/results-standard-rows/anchors.json")
    assert bank["original"]==bank["rows"]==4096 and bank["rows_excluded"]==0
    rows=[];manifest={};diagnostics={};arrays={};class_ids={}
    report_paths=[]
    for project in PROJECTS:
        root=WORK/project;d=root/"results"
        for first in sorted(d.glob("*sketchy_1.json")):
            diagnostic=first.name.startswith(("crossover-","error-localization-"))
            if not diagnostic and "full-" not in first.name:continue
            second=first.with_name(first.name.replace("sketchy_1","sketchy_2"))
            if not second.exists():continue
            records=[read(first),read(second)]
            kind=first.name.removesuffix("-sketchy_1.json").removesuffix("-full")
            prefix=project+"/"+kind
            assert records[0]["sources"]==records[1]["sources"] and records[0]["scores"].keys()==records[1]["scores"].keys()
            for name,h in records[0]["sources"].items():assert sha(root/name)==h,(project,name)
            for s,f,j in zip(SPLITS,(first,second),records,strict=True):
                assert j["split"]==s and j["bank"]==bank["bank_sha256"]
                for role,count in (("sketch","queries"),("photo","photos")):
                    measured=audit["splits"][s][role]
                    assert j[count]==measured["rows"] and j["coverage"][role]["path_sha256"]==measured["historical_order_sha256"]
                per=f.with_suffix(".npz")
                assert sha(per)==j["npz_sha256"]
                key=prefix+"/"+s
                manifest[key]={"result":f.name,"result_sha256":sha(f),"original_per_query_sha256":sha(per),
                    "sources":j["sources"],"hardware":j["hardware"],"seed":j["seed"],"bank":j["bank"]}
                report_paths.append((project+"/"+f.name,f))
                with np.load(per,allow_pickle=False) as a:
                    assert np.array_equal(a["query_index"],np.arange(j["queries"]))
                    if s in class_ids:assert np.array_equal(class_ids[s],a["class_id"])
                    class_ids[s]=a["class_id"]
                    for arm,v in j["scores"].items():
                        arr=a[arm]
                        assert arr.shape==(j["queries"],2) and np.isfinite(arr).all()
                        assert np.max(np.abs(arr.mean(0,dtype=np.float64)*100-v))<2e-6
                        arrays[key+"/"+arm]=arr
                    if diagnostic or project=="text-bottleneck-fibers":
                        for field in a.files:
                            if field.startswith(("derivative_","same_support_","same_error_","native_angle_","assignment_","margin_")) or field=="blind_mass":
                                arrays[key+"/"+field]=a[field]
                diagnostics[key]={k:v for k,v in j.items() if k in (
                    "conditional_swaps","source_photo_joined","eligible_for_swap","distinct_source_photos",
                    "word_branch_ap_precision_permutation_error","strict_top1_errors","error_pair_word_correct_geometry_correct",
                    "class_map","paired_map_gain_vs_actual_95ci","diagnostics","natural_different_class_pairs","paired_map_95ci",
                    "hub_diagnostics","single_minus_two_95ci","median_variation")}
            for arm in records[0]["scores"]:
                a,b=(v["scores"][arm] for v in records)
                uses_peer = needs_peer_data(kind, arm)
                rows.append({"project":project,"study":kind,"arm":arm,"label_only_diagnostic":int(uses_peer),
                    "ext1_map":a[0],"ext1_p100":a[1],"ext2_map200":b[0],"ext2_p200":b[1],
                    "mean_map":(a[0]+b[0])/2,"meets_both":int(not uses_peer and min(a[0],b[0])>=75)})
    assert rows
    table=io.StringIO();writer=csv.DictWriter(table,fieldnames=list(rows[0]),lineterminator="\n");writer.writeheader();writer.writerows(rows)
    metadata={"studies":len(manifest)//2,"rows":len(rows),"manifest":manifest,"audit":audit,"anchors":bank["rows"],
        "bank_sha256":bank["bank_sha256"],"rule":"Labels in crossover and error-localization are only diagnostic. Official target: a single deployable frozen configuration, >=75 mAP unrounded on every split."}
    packed=io.BytesIO();np.savez_compressed(packed,**arrays,**{"class_id/"+s:v for s,v in class_ids.items()})
    tmp=target/"evidence.partial"
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        z.writestr("comparison.csv",table.getvalue());z.writestr("audit.json",json.dumps(metadata,indent=2)+"\n")
        z.writestr("diagnostics.json",json.dumps(diagnostics,indent=2)+"\n");z.writestr("per-query.npz",packed.getvalue())
        for key,f in report_paths:z.write(f,key)
        for project in PROJECTS:
            d=WORK/project/"results"
            for f in d.glob("*.json"):
                if "pilot-" in f.name or "shortlist" in f.name:z.write(f,project+"/"+f.name)
        for project,folder,pattern in (("patch-context-transport","carriers","encoder-*.json"),
                                       ("patch-evidence-cancellation","local-evidence","worker-*.json")):
            for f in (WORK/project/folder).glob(pattern):z.write(f,project+"/"+folder+"/"+f.name)
    out=target/"evidence.zip";tmp.replace(out)
    print(json.dumps({"bytes":out.stat().st_size,"sha256":sha(out),"studies":metadata["studies"],"rows":len(rows)}),flush=True)


if __name__=="__main__":main()
