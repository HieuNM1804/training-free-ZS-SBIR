"""Label-based diagnosis of headroom in a specified finite set of visual score functions."""

import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.fixed_photo_reference import bank


ARMS=[
    ("latent-evidence-sbir","results","likelihood-","baseline1"),
    ("latent-evidence-sbir","results","likelihood-","previous"),
    ("attention-contrast-sbir","results","","contrast_sum/b1"),
    ("foreground-support-sbir","results","","object/untouched_text"),
    ("fixed-photo-reference-sbir","results-standard-rows","","centered_image_b1"),
    ("fixed-photo-reference-sbir","results-standard-rows","analogy-small-","white_b1"),
    ("direct-patch-correspondence","results","","quadratic/b1"),
]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def run():
    result={}
    for split in bank.SPLITS[:2]:
        ap=[]
        hashes={}
        source_rows=None
        for project,folder,prefix,arm in ARMS:
            f=bank.ROOT.parent/project/folder/(prefix+"full-"+split+".npz")
            record=read(f.with_suffix(".json"))
            hashes[project+"/"+arm]=sha(f)
            assert record["npz_sha256"]==hashes[project+"/"+arm]
            with np.load(f,allow_pickle=False) as arr:
                assert np.array_equal(arr["query_index"],np.arange(record["queries"]))
                if source_rows is None:
                    source_rows=arr["class_id"].copy()
                else:
                    assert np.array_equal(source_rows,arr["class_id"])
                ap.append(arr[arm][:,0]*100.)
        matrix=np.stack(ap,axis=1).astype(np.float64)
        oracle=matrix.max(1)
        informative=(matrix[:,1:].max(1)>matrix[:,0])
        strata={}
        for i,name in enumerate(record["classes"]):
            ix=(source_rows==i)
            strata[name]={"queries":int(ix.sum()),"b1":float(matrix[ix,0].mean()),
                "per_query_oracle":float(oracle[ix].mean()),
                "queries_where_a_visual_arm_improves_b1":int(informative[ix].sum())}
        best=int(matrix.mean(0).argmax())
        result[split]={"queries":len(matrix),"official_gallery_rows":record["photos"],
            "arm_means":{a[-1]:m for a,m in zip(ARMS,matrix.mean(0).tolist())},
            "best_fixed_in_set":ARMS[best][-1],"best_fixed_map":float(matrix[:,best].mean()),
            "per_query_label_oracle_map":float(oracle.mean()),
            "per_query_label_oracle_minus_best_fixed":float((oracle-matrix[:,best]).mean()),
            "queries_where_all_arms_below_75_ap":int((oracle<75).sum()),
            "queries_where_a_visual_arm_improves_b1":int(informative.sum()),"classes":strata,"inputs":hashes}
    report={"meaning":"Oracle picks the best measured AP for each query using benchmark labels. It is a diagnostic only, and bounds only the listed finite set of arms.",
        "arms":ARMS,"splits":result,"source_sha256":sha(Path(__file__))}
    f=bank.DEST/"query-gaps.json"
    f.with_suffix(".partial").write_text(json.dumps(report,indent=2)+"\n")
    f.with_suffix(".partial").replace(f)
    for s,x in result.items():
        print(s,x["best_fixed_in_set"],round(x["best_fixed_map"],4),round(x["per_query_label_oracle_map"],4),
              x["queries_where_all_arms_below_75_ap"],flush=True)


if __name__=="__main__":run()
