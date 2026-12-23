"""Aggregate preselected hard pairs with equal weight for baseline order and class."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("/kaggle/working/clip-rank")


def win(real, other):
    return float(real > other) + .5 * float(real == other)


def stratified(classes, rows, seed=42):
    arr = np.full((len(classes),2,3), np.nan)
    hard = [r for r in rows if "pos" in r]
    for c, name in enumerate(classes):
        for j in range(2):
            group = [r for r in hard if r["class_name"] == name and r["correct_first"] == bool(j)]
            if not group:
                continue
            actual = [win(r["pos_actual"],r["neg_actual"]) for r in group]
            scrambled = [win(r["pos_permuted"],r["neg_permuted"]) for r in group]
            arr[c,j] = [np.mean(actual),np.mean(scrambled),
                        np.mean([r["pos_actual"]-r["neg_actual"] for r in group])]
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(classes),size=(10000,len(classes)))
    def mean(a, axis):
        # An individual order stratum can be missing for some classes.
        n = np.isfinite(a).sum(axis=axis)
        return np.nansum(a,axis=axis)/np.maximum(n,1)
    bootstrap = mean(arr[draws],1).mean(1)
    if np.any((np.isfinite(arr[:,:,0])[draws].sum(1)==0)):
        raise ValueError("Missing a whole bootstrap order stratum")
    point = mean(arr,0).mean(0)
    actual, perm = bootstrap[:,0],bootstrap[:,1]
    interval = lambda x: np.quantile(x,[.025,.975]).tolist()
    return {"classes":len(classes),"classes_by_order":[int(i) for i in np.isfinite(arr[:,:,0]).sum(0)],
            "hard_rows":len(hard),"by_order_n":[sum(r["correct_first"]==bool(j) for r in hard) for j in range(2)],
            "hard_actual":float(point[0]),"ci_actual":interval(actual),
            "hard_permuted":float(point[1]),"actual_minus_permuted":float(point[0]-point[1]),
            "ci_actual_minus_permuted":interval(actual-perm),"mean_hard_R2_difference":float(point[2]),
            "by_order_actual":mean(arr,0)[:,0].tolist(),
            "easy":{key:{method:float(np.mean([win(r[f"{key}_{method}"],r[f"unrelated_{method}"]) for r in rows]))
                        for method in ("actual","permuted")} for key in ("source","peer")}}


def main():
    classes = json.loads((ROOT / "classes.json").read_text())
    shared = set(classes["sketchy_1"]) & set(classes["sketchy_2"])
    for s in ("sketchy_1","sketchy_2"):
        both = [ROOT/f"regional-decisions-{s}-{j}.json" for j in range(2)]
        parsed = [json.loads(f.read_bytes()) for f in both]
        assert len(set(t["code_sha256"] for t in parsed)) == 1
        names = classes[s]
        assert all(t["classes"]==names and t["seed"]==42 for t in parsed)
        rows = sum([t["rows"] for t in parsed],[])
        if len(set(r["source"] for r in rows)) != len(rows) or len(rows)!=64*len(names):
            raise ValueError("A source was lost or counted twice")
        for r in rows:
            r["class_name"] = names[r["cls"]]
        private = [c for c in names if c not in shared]
        all_stats = stratified(names,rows)
        private_stats = stratified(private,[r for r in rows if r["class_name"] in private])
        table = {"split":s,"panel":len(rows),"predeclared_pass_on_split":
                 bool(all_stats["ci_actual"][0]>.5 and all_stats["ci_actual_minus_permuted"][0]>0
                      and private_stats["hard_actual"]>.5 and private_stats["actual_minus_permuted"]>0),
                 "all":all_stats,"private":private_stats,"code_sha256":parsed[0]["code_sha256"],
                 "analysis_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 "input_sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in both}}
        (ROOT/f"regional-diagnosis-{s}.json").write_text(json.dumps(table,indent=2)+"\n")
        print(json.dumps({"s":s,"pass":table["predeclared_pass_on_split"],"all":all_stats,"private":private_stats}))


if __name__=="__main__":
    main()
