"""Count original benchmark and support rows, including all repeats, before reporting."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.fixed_photo_reference import bank
from experiments.text_visual_fusion import encode,evaluate


def audit():
    old={x["split"]:x for x in evaluate.read(evaluate.HIST/"summary.json")["results"]}
    manifests={s:evaluate.read(bank.OLD/s/"rows.json") for s in bank.SPLITS}
    # Cache disk reads only. Counts and ordered hashes below iterate every original split row.
    paths=sorted(set(p for row in manifests.values() for p in row))
    with ThreadPoolExecutor(4) as pool:hashes=dict(zip(paths,pool.map(bank.pixhash,paths),strict=True))
    report={}
    for s,rows in manifests.items():
        roles={}
        for role in ("sketch","photo"):
            listed=sorted(p for p in rows if p.split("/")[1]==role)
            canon=["/kaggle/working/clip-rank/"+p.split("/",1)[0]+"/input/"+p.split("/",1)[1] for p in listed]
            counts=Counter(hashes[p] for p in listed)
            archive=old[s]["coverage"][role]
            assert len(listed)==archive["count"] and encode.rows_digest(canon)==archive["path_sha256"]
            roles[role]={"rows":len(listed),"historical_order_sha256":archive["path_sha256"],
                "distinct_byte_values":len(counts),"rows_beyond_first_equal_bytes":sum(n-1 for n in counts.values()),
                "rows_in_repeated_content_groups":sum(n for n in counts.values() if n>1),"rows_excluded":0}
        report[s]=roles
    encode.write_json(bank.DEST/"original-rows-audit.json",{"splits":report,
         "unit":"One record per original path occurrence, official ordered hashes verified. Equal bytes are counted separately.",
         "source":encode.sha(__file__)})
    print(report,flush=True)


if __name__=="__main__":audit()
