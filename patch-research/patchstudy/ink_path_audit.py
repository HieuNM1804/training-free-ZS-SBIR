"""Portable verification of reported branch inputs, measures and locked criteria."""
from cr_audit import read,same,ROOT
import hashlib
import json

JOBS="ink_paths ink_select ink_retrieval ink_effect ink_recheck".split()
METHODS="joint raw shift near previous fp uniform".split()
CONTROLS=["fp","previous","shift","raw"]

def verify_sources():
    h=read("ink_input_manifest")
    assert h["gpu"]=="Tesla T4" and h["notebook"]=="training-free.ipynb"
    assert h["branch"]=="research/sketch-patch-input-paths" and h["protocol"]=="2a871d7b"
    assert h["followup"]=="62182bbb"
    assert h["bias"]=="e3714988"
    seen=set()
    assert len(h["first_session"])==9 and len(h["second_session"])==13
    assert set(h["first_session"])|set(h["second_session"])==set(h["sha256"])
    recovered="ink_restore ink_rebuild ink_return ink_qgrestore ink_recover".split()
    for name in JOBS+["ink_regret","ink_bias"]+recovered:
        cfg=read(name)
        assert cfg["args"]==[name+".py"] and cfg["tag"]==name
        for key,parent in [("files",ROOT),("base",ROOT.parent/"ab_src")]:
            for rel,sha in cfg[key].items():
                path=parent/rel
                data=path.read_text(encoding="utf-8-sig").encode()
                assert hashlib.sha256(data).hexdigest()==sha,path
                if path.suffix==".py":
                    compile(data,rel,"exec")
                seen.add(path)
        for j in ("2" if name in ["ink_qgrestore","ink_recover"] else "12"):
            raw=json.dumps(read(name,j),allow_nan=False).encode()
            assert hashlib.sha256(raw).hexdigest()==h["sha256"][name+"_"+j+".json"]
    print(len(seen),"files and",len(h["sha256"]),"reports verified")

def check_recovery(j):
    manifest=read("ink_input_manifest")["sha256"]
    enc=read("ink_paths",j)
    restore=read("ink_restore",j)
    build=read("ink_rebuild",j)
    done=read("ink_return",j)
    for k in ("n","rgb","tokens","mass","sha"):
        assert restore[k]==enc[k]
    assert restore["max_error"]<.0001
    assert build["vectors"]==restore["sha"] and build["photos"]==read("cr_propose",j)["photos"]
    assert build["choices"]==read("ink_select",j)["sha"] and build["native"]==read("ink_retrieval",j)["sha"]
    assert all(done[k]==v for k,v in build.items())
    assert done["sha"]==manifest["ink_bias_"+j+".json"]
    if j=="2":
        q=read("ink_qgrestore",j)
        old=read("cr_qgrank",j)
        assert q["text"]==old["text"]
        for name,panel in [("full","full"),("a","ab"),("b","ba")]:
            assert q["groups"][name]["sha"]==old[name]
            assert q["groups"][name]["n"]==read("cr_grade",j)[panel]["miss"]["n"]
        summary=read("ink_recover",j)
        assert summary["groups"]==q["sha"] and summary["rebuild"]==build["native"]
        assert len(summary["sha"])==3
        for name,sha in summary["sha"].items():
            assert manifest[name+"_2.json"]==sha
    print("Ext-"+j,"restored vectors, choices and AP matrices exactly match")

def check_effect(x,y,ref):
    for v,t in [(x,"subset_any"),(y,"subset_ink")]:
        assert v["n"]==ref["white"] and 0<v["classes"]<=ref["classes"]
        b,c,p,f=v["ap"]
        same(f,ref[t],.005)
        for (name,ci),u,d,delta in zip(v["effects"].items(),v["up"],v["down"],
                                      (f-p,f-c,c-b,p-b,f-c-p+b,f-b),strict=True):
            same(ci[0],delta)
            assert ci[1]<=ci[2] and 0<=u<=u+d<=v["n"]
        same(p-c,v["peer_minus_cls"][0])
        assert all(0<=v0<=100.001 for v0 in v["ap"]+v["precision"])
    same(x["ap"][3]-y["ap"][3],x["f_over_other"][0])
    same(-x["f_over_other"][0],y["f_over_other"][0])
    same(x["f_over_other"][0],ref["subset_gap"][0],.005)

def check_regret(j,sel,result,ceiling):
    regret=read("ink_regret",j)
    for h in ("all","miss"):
        base=result["full"][h]
        for c,tag in enumerate(METHODS[:4]):
            d=regret[h][tag]
            assert d["n"]==base["n"] and 0<=d["wrong_group"]<=d["n"]
            assert d["drawn"]==d["ink"]["n_chosen"]==d["n"]-d["white"]["n_chosen"]
            if h=="all":
                assert d["drawn"]==sel["full"]["drawn"][c]
            same(d["fp"],base["ap"][5])
            same(d["selected"],base["ap"][c])
            same(d["ceiling"],ceiling[h]["full"]["best"],.005)
            same(d["group"][0]+d["position"][0],d["total"][0])
            same(d["ceiling"]-d["selected"],d["total"][0])
            same(d["ceiling"]-d["same_group_ceiling"],d["group"][0])
            same(d["two"]-d["fp"],d["two_minus_fp"][0])
            same(d["two"]-d["selected"],d["two_minus_selected"][0])
            assert d["selected"]<=d["two"]<=d["ceiling"]
            same(sum(d[x]["n_chosen"]*d[x]["mean_selected"] for x in ("ink","white"))/d["n"],d["selected"])
            for name in ("ink","white"):
                assert 0<d[name]["n"]<=d["n"] and 0<=d[name]["rate"][0]<=100

def check_bias(j,sel,result):
    data=read("ink_bias",j)
    assert data["conditions"]==["B","C","P","F"]
    assert data["white"]["n"]==data["drawn"]["n"]==data["white_minus_drawn"]["n"]
    def verify_means(group):
        for metric in ("ap","precision","margin"):
            r=group[metric]
            b,c,p,f=r["means"]
            for key,expected in zip(("cls","peers","cls_only","peers_only","interaction"),
                                    (f-p,f-c,c-b,p-b,f-c-p+b)):
                same(expected,r[key][0])
                assert r[key][1]<=r[key][2]
    for tag in ("white","drawn","white_minus_drawn"):
        verify_means(data[tag])
    for metric in ("ap","precision","margin"):
        for i in range(4):
            same(data["white"][metric]["means"][i]-data["drawn"][metric]["means"][i],
                 data["white_minus_drawn"][metric]["means"][i])
    for tag in ("joint","near","previous"):
        idx=METHODS.index(tag)
        d=data[tag]
        n=sel["n"]
        assert d["all"]["n"]==n and d["drawn"]["n"]==sel["full"]["drawn"][idx]
        assert d["white"]["n"]+d["drawn"]["n"]==n
        for group in d.values():
            verify_means(group)
        for metric in ("ap","precision","margin"):
            for i in range(4):
                same(sum(d[q]["n"]*d[q][metric]["means"][i] for q in ("drawn","white"))/n,
                     d["all"][metric]["means"][i])
            if metric!="margin":
                same(d["all"][metric]["means"][3],result["full"]["all"][metric][idx])

def verify(j):
    enc,sel,result,eff,replay=(read(k,j) for k in JOBS)
    ink=read("ink_encode",j)
    ceiling=read("ink_check",j)
    transfer=read("ink_transfer",j)
    src=read("cr_propose",j)
    old=read("ce_base",j)
    grade=read("cr_grade",j)
    n=src["n"]
    assert n==enc["n"]==sel["n"]==replay["kd"]["n"]
    assert enc["rgb"]==ink["rgb"] and enc["mass"]==ink["mass"] and enc["white"]==ink["white"]
    assert enc["tokens"]==src["tokens"] and enc["sha"]==sel["paths"]
    assert sel["sha"]==result["selected"] and result["sha"]==eff["source_ap"]
    assert enc["direct_n"]==36 and max(enc["errors"]+[enc["direct_max"]])<.0001
    assert result["methods"]==METHODS and sel["methods"]==METHODS[:-1]
    assert eff["conditions"]==["B","C","P","F"]
    assert eff["effect_order"]==["F-P","F-C","C-B","P-B","interaction","F-B"]
    for key,panel in [("full","full"),("ab","a"),("ba","b")]:
        c=sel[panel]
        assert c["k"]==src[panel]["k"]
        assert all(0<=z<=t<=n for z,t in zip(c["zero"],c["ties"],strict=True))
        assert all(0<=z<=n for z in c["drawn"]) and all(0<=v<=100 for v in c["best_pct"])
        assert replay[panel]==17*49*3
        for sub in ("all","miss"):
            z=result[key][sub]
            assert z["n"]==grade[key][sub]["n"]==z["same_as_primary"][0]
            assert 0<z["eligible"]<=z["n"] and all(0<=v<=z["eligible"] for v in z["hits3"])
            assert all(0<=a<=b<=z["white_wins"]<=z["n"]
                       for a,b in zip(z["won_white"],z["chose_white"],strict=True))
            assert all(0<=v<=100.001 for v in z["ap"]+z["precision"])
            for i,tag in enumerate(METHODS[1:],1):
                ci=z["diff"][tag]
                same(z["ap"][0]-z["ap"][i],ci[0])
                assert ci[1]<=ci[2]
            if key=="full":
                oracle=ceiling[sub]["full"]
                assert z["white_wins"]==oracle["n"]-oracle["retained_ink"]
                assert z["eligible"]==ceiling[sub]["improving"]["n"]
            else:
                name="all" if sub=="all" else "source"
                info=eff[key][name]
                ref=transfer[key]["primary"][name]
                assert z["white_wins"]==ref["white"]
                same(z["ap"][5],ref["fp"],.005)
                a,b=info["white"],info["drawn"]
                check_effect(a,b,ref)
                for tag,field in [("F-P","cls"),("F-C","peers")]:
                    same(a["effects"][tag][0]-b["effects"][tag][0],info["difference_"+field][0])
        if key!="full":
            q=replay["intervention"][key]
            assert q["selected"]==result[key]["all"]["white_wins"] and q["n"]==144
            assert sum(q["mean_err"])/2<.01
    check_regret(j,sel,result,ceiling)
    check_bias(j,sel,result)
    check_recovery(j)
    z=result["full"]["all"]
    same(z["ap"][-1],read("ce_constrained",j)["real_then_42_43_44"][0][4],.005)
    for u,field in enumerate(["ap","precision"]):
        same(z[field][0],replay["kd"]["ap_precision"][u],.001)
        same(z[field][5],old["fp"][u],.005)
        same(z[field][4],old["old"][u],.01)
        same(result["qe"]["mean"][u],old["qe"][u],.01)
    assert max(replay["kd"]["max_err"])<.001
    same(z["ap"][0]-result["qe"]["mean"][0],result["qe"]["diff"][0])
    sources=all(eff[h]["all"]["white"]["effects"][tag][1]>0 for h in ("ab","ba") for tag in ("F-P","F-C"))
    gains=z["diff"]["fp"][0]>=5 and all(z["diff"][k][1]>0 for k in CONTROLS)
    halves=all(result[h]["all"]["diff"][tag][0]>0 for h in ("ab","ba") for tag in CONTROLS)
    print("Ext-"+j,"joint, FP, previous",z["ap"][0],z["ap"][5],z["ap"][4])
    print("Source evidence, full score, held-out comparison, centroid",
          sources,gains,halves,result["qe"]["diff"][0]>0)
    return sources,gains and halves and result["qe"]["diff"][0]>0

if __name__=="__main__":
    verify_sources()
    flags=[verify(j) for j in "12"]
    print("Both splits pass mechanisms",all(x for x,y in flags),"and retrieval",all(y for x,y in flags))
