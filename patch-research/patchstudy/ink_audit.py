"""Read the archived reports and verify the frozen outcome, without a GPU."""
import hashlib
import json
from cr_audit import ROOT,read,same

JOBS="ink_encode ink_scores ink_measure ink_verify ink_check".split()
ALL_JOBS=JOBS+["ink_transfer","ink_classes"]

def sources():
    report=read("ink_manifest")
    assert report["gpu"]=="Tesla T4" and report["notebook"]=="training-free.ipynb"
    assert report["protocol"]=="642dd5f6" and report["followup"]=="5ab02bb8"
    seen=set()
    transfer=read("ink_transfer_manifest")
    assert transfer["gpu"]==report["gpu"] and transfer["notebook"]==report["notebook"]
    assert transfer["protocol"]=="adfa1bd1" and transfer["branch"]==report["branch"]
    extra=read("ink_classes_manifest")
    assert extra["gpu"]==report["gpu"] and extra["notebook"]==report["notebook"]
    assert extra["protocol"]=="bfd667f1" and extra["branch"]==report["branch"]
    hashes={**report["sha256"],**transfer["sha256"],**extra["sha256"]}
    for tag in ALL_JOBS:
        config=read(tag)
        assert config["tag"]==tag and config["args"]==[tag+".py"]
        for folder,key in [(ROOT,"files"),(ROOT.parent/"ab_src","base")]:
            for name,sha in config[key].items():
                path=folder/name
                data=path.read_text(encoding="utf-8-sig").encode()
                assert hashlib.sha256(data).hexdigest()==sha,path
                if path.suffix==".py":
                    compile(data,name,"exec")
                seen.add(path)
        for j in "12":
            blob=json.dumps(read(tag,j),allow_nan=False).encode()
            assert hashlib.sha256(blob).hexdigest()==hashes[f"{tag}_{j}.json"]
    print(len(seen),"input files,",2*len(ALL_JOBS),"GPU reports confirmed")

def check_average(row):
    assert 0<row["classes"]<=row["n"]
    values=row["mean"]
    assert all(0<=x<=100 for x in values)
    assert len(row["pixel_minus"])==len(values)-1
    for x,(delta,low,high) in zip(values[1:],row["pixel_minus"]):
        same(values[0]-x,delta)
        assert low<=high

def check_ap(x,d,base):
    full=x["full"]
    assert full["n"]==d["n"] and full["with_repeat"]==d["positive"]
    same(full["fp"],base,.005)
    q,r=x["with_repeat"],x["no_repeat"]
    assert q["n"]==full["with_repeat"] and q["n"]+r["n"]==full["n"]
    assert x["improve_no_repeat"]["n"]==x["improving"]["n"]-x["improving"]["with_repeat"]
    for z in [full,q,r,x["improving"],x["improve_no_repeat"]]:
        assert 0<=z["retained_repeat"]<=z["retained_ink"]<=z["n"]
        assert z["retained_repeat"]<=z["with_repeat"]<=z["n"]
        assert 0<=z["best_ink"]<=z["best"]<=100.001
    for field in ("fp","best","best_ink"):
        same((q["n"]*q[field]+r["n"]*r[field])/full["n"],full[field])
    for field in ("retained_ink","retained_repeat"):
        assert full[field]==q[field]+r[field]
    same(full["best"]-full["best_ink"],x["ink_loss"][0])
    same(q["best"]-x["repeat_best"],x["loss_when_available"][0])
    assert x["repeat_best"]<=q["best_ink"]+1e-6
    means=x["selected"]
    same(full["fp"],means[2])
    assert all(0<=z<=full["best_ink"]+.0001 for z in [means[0],means[1],means[3]])
    for z,delta in zip(means[1:],x["diff"]):
        same(means[0]-z,delta[0])
    assert all(0<=z<=100 for z in x["top3"])

def verify(j):
    enc,sc,m,v,ap=(read(tag,j) for tag in JOBS)
    g,flat=read("cr_grade",j),read("cr_blank",j)
    n=read("cr_propose",j)["n"]
    assert n==enc["n"]==sc["n"]==m["all"]["n"]
    assert enc["rgb"]==flat["rgb"] and enc["white"]==flat["full"]["all"]["white"][0]
    assert m["mode"]==flat["full"]["miss"]["mode"]
    assert sc["empty_sketch"]==0
    assert sc["replayed_lists"]==49*4*sum(min(n-i,96) for i in range(0,n,1920))
    assert m["methods"]==["pixel","fp_cos","turn","ink","mix","uniform"]
    assert m["conditions"]==["unmodified","pixel","turn"]
    assert v["images"]==9 and v["max_token_diff"]<5e-5
    assert ap["kd_n"]==96 and ap["kd_max"]<.001
    assert ap["selected_columns"]==["pixel","fp_cos","fp","uniform"]
    same(ap["all"]["full"]["best"],read("ce_constrained",j)["real_then_42_43_44"][0][2],.005)
    for name,key in [("miss","full"),("a","ab"),("b","ba"),("all","full")]:
        z=m[name]
        ref=g[key]["all" if name=="all" else "miss"]
        size=z["n"]
        assert size==ref["n"]==z["hit"]["n"]==z["own_hit"]["n"]
        assert z["auc"]["n"]==z["near"]["n"]
        assert max(0,z["positive"]+z["negative"]-size)<=z["auc"]["n"]<=min(z["positive"],z["negative"])
        assert z["own"]["n"]<=z["auc"]["n"] and z["hit"]["mean"][0]<=100*z["positive"]/size+.00001
        for cat in ("hit","auc","near","own","own_hit"):
            check_average(z[cat])
        same(z["hit"]["mean"][0],z["own_hit"]["mean"][0])
        for cat in ("auc","near"):
            same(z[cat]["mean"][-1],50)
        for row in z["effect"].values():
            for score,delta in zip(row["mean"][1:],row["change"]):
                same(score-row["mean"][0],delta[0])
        if name in ("miss","all"):
            assert v[name]["n"]==z["auc"]["n"] and max(v[name]["error"])<1e-5
            check_ap(ap[name],z,ref["means"][4][0])
    primary=m["miss"]
    passes_ci=all(r[1]>0 for r in primary["auc"]["pixel_minus"])
    signs=all(r[0]>0 for k in ("a","b") for r in m[k]["auc"]["pixel_minus"])
    top=all(r[0]>0 for r in primary["hit"]["pixel_minus"])
    print("Ext-"+j,"passes CI, halves, top",passes_ci,signs,top)
    print("Selected AP",ap["all"]["selected"],"eligible",primary["auc"]["n"])
    return passes_ci and signs and top

def test_transfer(j):
    tr=read("ink_transfer",j)
    baseline=read("ce_source",j)
    copies=read("cr_copies",j)
    for key,other in [("ab","ba"),("ba","ab")]:
        assert tr[key]["excluded"]==copies[key]["excluded"]
        for name,ctrl in [("all","all"),("fixed","both"),("source","source")]:
            a=tr[key]["primary"][name]
            b=tr[key]["distinct"][name]
            ref=baseline[key][ctrl]
            assert ref["n"]==a["n"]==b["n"] and ref["classes"]==a["classes"]
            same(a["fp"],ref["ap"][0],.005)
            same(a["old"],ref["ap"][4],.005)
            assert a["white"]==b["white"] and a["source_gap"]==b["source_gap"]
            if name!="source":
                rev=tr[other]["primary"][name]
                assert a["white"]==rev["target_white"] and a["overlap"]==rev["overlap"]
            for z in (a,b):
                assert 0<=z["overlap"]<=min(z["white"],z["target_white"])<=z["n"]
                assert sum(z["wins_ties_losses"])==z["white"] and z["source_gap"][0]>0
                same(z["any"]-z["ink"],z["gap"][0])
                same(z["subset_any"]-z["subset_ink"],z["subset_gap"][0])
                same(z["subset_gap"][0]*z["white"]/z["n"],z["gap"][0])
                for field in ("gap","source_gap","subset_gap"):
                    assert z[field][1]<=z[field][2]
        print("Ext-"+j,key,"AP difference on held-out photos",tr[key]["primary"]["source"]["gap"])
    return all(tr[k]["primary"]["source"]["gap"][1]>0 for k in ("ab","ba"))

def check_groups(j):
    d=read("ink_classes",j)
    assert d["common"]==read("cr_blank",j)["full"]["miss"]["mode"]
    transfer=read("ink_transfer",j)
    for key in ["ab","ba"]:
        for mask in ["all","source"]:
            result=d[key][mask]
            full=result["full"]
            leave=result["except_common"]
            classes=result["classes"]
            ref=transfer[key]["primary"][mask]
            assert full["n"]==ref["n"] and full["selected"]==ref["white"]
            same(full["ap"],ref["gap"][0])
            assert full["wtl"]==ref["wins_ties_losses"]
            for s in [full,leave,*classes.values()]:
                blocks=[s[k] for k in ("both","only_white","only_drawn","neither")]
                assert sum(s["wtl"])==s["selected"]==sum(r[0] for r in blocks)
                same(sum(r[1] for r in blocks),s["sum_ap"],.001)
                same(s["sum_ap"]/s["n"],s["ap"])
                same(sum(r[2] for r in blocks)/s["n"],s["pp100"])
            for group in (list(classes.values()),[classes[d["common"]],leave]):
                assert sum(s["n"] for s in group)==ref["n"]
                assert sum(s["selected"] for s in group)==ref["white"]
                same(sum(s["sum_ap"] for s in group),full["sum_ap"],.001)
            same(leave["ci"][0],leave["ap"])
        print("Ext-"+j,key,"class checks passed on",len(classes),"classes")

if __name__=="__main__":
    sources()
    assert read("ink_encode","1")["mapping"]==read("ink_encode","2")["mapping"]
    results=[verify(j) for j in "12"]
    print("Both splits meet promotion criteria",all(results))
    transfer=[test_transfer(j) for j in "12"]
    print("Cost of excluding blank positions confirmed",all(transfer))
    for j in "12":
        check_groups(j)
