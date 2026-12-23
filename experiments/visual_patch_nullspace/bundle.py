"""Verify the frozen scores, gallery order and source code before exporting this transfer experiment."""

import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results"
SPLITS=("sketchy_1","sketchy_2","tuberlin")


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def run():
    lock=read(OUT/"decision.json");ls=digest(OUT/"decision.json")
    receipt=read(OUT/"transfer-receipt.json")
    assert receipt["decision_sha256"]==ls and not receipt["canonical_result_before_start"]
    assert lock["transfer_eligible"] and len(lock["eligible"])==2
    base=Path("/kaggle/working/fixed-photo-reference-sbir/results-standard-rows")
    bank=read(base/"anchors.json");orig=read(base/"original-rows-audit.json")
    assert bank["bank_sha256"]==lock["bank"] and bank["rows_excluded"]==0 and bank["rows"]==4096
    assert all(digest(ROOT/p)==sha for p,sha in lock["sources"].items())
    export=OUT/"export";export.mkdir(exist_ok=True)
    file=export/"evidence.zip";tmp=file.with_suffix(".partial")
    packed=set();manifest={};extra={};rows=[];replay={};canonical={}
    def csv_text(table):
        s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(table[0]),lineterminator="\n")
        w.writeheader();w.writerows(table);return s.getvalue()
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for stage in ("full","intervention","lexical-controls","canonical"):
            records=[]
            for split in (SPLITS if stage=="canonical" else SPLITS[:2]):
                f=OUT/f"{stage}-{split}.json";v=read(f);npz=f.with_suffix(".npz")
                assert v["bank"]==lock["bank"] and v["seed"]==42 and digest(npz)==v["npz_sha256"]
                for rel,h in v["sources"].items():
                    assert digest(ROOT/rel)==h
                    if rel not in packed:
                        z.write(ROOT/rel,"source/"+rel);packed.add(rel)
                for role,field in (("sketch","queries"),("photo","photos")):
                    ref=orig["splits"][split][role]
                    assert v[field]==ref["rows"] and v["coverage"][role]["path_sha256"]==ref["historical_order_sha256"]
                with np.load(npz,allow_pickle=False) as a:
                    np.testing.assert_array_equal(a["query_index"],np.arange(v["queries"]))
                    for n,val in v["scores"].items():
                        assert a[n].shape==(v["queries"],2)
                        np.testing.assert_allclose(100*a[n].mean(0,dtype=np.float64),val,rtol=0,atol=2e-6)
                    for n,val in v.get("stat_means",{}).items():
                        np.testing.assert_allclose(a[n].mean(0,dtype=np.float64),val,atol=1e-8,rtol=0)
                    for n,val in v.get("forecast_means",{}).items():
                        t=a["forecast/"+n]
                        if n.startswith("redraw/"):t=t[a["peer_valid"]]
                        np.testing.assert_allclose(t.mean(0,dtype=np.float64),val,atol=1e-8,rtol=0)
                    if stage=="canonical":
                        assert v["decision_sha256"]==ls and v["sources"]==lock["sources"]
                        canonical[split]=v
                        if split in SPLITS[:2]:
                            with np.load(OUT/f"full-{split}.npz") as full:
                                for name in a.files:
                                    if name in v["scores"]:
                                        err=float(np.abs(a[name]-full[name]).max())
                                        assert err==v["per_query_error"][name] and err<1e-6
                            historical=Path("/kaggle/working/distinct-b1-witness/results")/f"canonical-{split}.npz"
                            with np.load(historical) as old:
                                delta=np.abs(a["base"]-old["independent/601/30/density"])
                                replay[split]={"max":delta.max(0).tolist(),"mean":delta.mean(0,dtype=np.float64).tolist(),
                                               "original_npz_sha256":digest(historical)}
                key=f.stem
                manifest[key]={"json_sha256":digest(f),"npz_sha256":digest(npz),"sources":v["sources"],
                            "queries":v["queries"],"photos":v["photos"],"hardware":v["hardware"]}
                z.write(f,"runs/"+f.name);z.write(npz,"runs/"+npz.name,compress_type=ZIP_STORED)
                extra[key]={k:v[k] for k in ("paired_95ci","query_invariance","gallery_invariance","photo_invariance",
                             "per_query_error","forecast_means","stat_means","max_error","alternate_null_probability_error",
                             "multiple_sources","source_joined","redraw_queries") if k in v}
                records.append(v)
            if stage!="canonical":
                a,b=records
                assert a["sources"]==b["sources"] and a["scores"].keys()==b["scores"].keys()
                for n,p in a["scores"].items():
                    r=b["scores"][n]
                    priv=stage=="intervention" and n!="observed"
                    rows.append({"study":stage,"arm":n,"diagnostic_only":int(priv),"ext1_map":p[0],"ext1_p100":p[1],
                                 "ext2_map200":r[0],"ext2_p200":r[1],"mean_map":(p[0]+r[0])/2,
                                 "both_sketchy_at_least_75":int(not priv and min(p[0],r[0])>=75)})
        for name in ("decision.json","shortlist.json","transfer-receipt.json","pilot-sketchy_1.json","pilot-sketchy_2.json",
                     "capture-tuberlin-0.json","capture-tuberlin-1.json","equivalence-sketchy_1-0.json","equivalence-sketchy_2-1.json"):
            z.write(OUT/name,"protocol/"+name)
        z.writestr("comparison.csv",csv_text(rows))
        z.writestr("canonical.json",json.dumps(canonical,indent=2))
        z.writestr("diagnostics.json",json.dumps(extra,indent=2))
        z.writestr("audit.json",json.dumps({"decision_sha256":ls,"public_commit":receipt["public_commit_before_transfer"],
              "manifest":manifest,"official_rows":orig,"anchor_sha256":lock["bank"],
              "anchor_rows":bank["rows"],"test_identical_anchors":bank["reference_rows_with_test_identical_bytes"],
              "earlier_baseline_replay":replay,"rows":len(rows),"sources":len(packed)},indent=2))
        z.write(Path(__file__),"source/experiments/visual_patch_nullspace/bundle.py")
    tmp.replace(file)
    print(json.dumps({"bytes":file.stat().st_size,"sha256":digest(file),"rows":len(rows),"runs":len(manifest)}))


if __name__=="__main__":run()
