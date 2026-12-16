"""Paired category and source results. Render a local HTML plot without external assets."""
import csv
import json

import numpy as np

from experiments.ext1_visual_error_audit.details import DIR, ci, cluster, load


def summarize():
    src, sm = load("source-discrimination")
    base, m = load("zero")
    assert m["seen"]==sm["seen"]==0
    labels = base["class_id"]
    by_name = []
    for k in ("source_id","class_id"):
        np.testing.assert_array_equal(src[k],base[k])
    full,_ = load("full-source")
    for key in ("source_id","class_id","photo_class"):
        np.testing.assert_array_equal(full[key],base[key])
    for mode in ("fields_all","fields","coverage","detail","multiplicity"):
        tag = "fields" if mode=="fields_all" else mode
        trial, info = load("mvp-"+tag)
        assert info["reference"]==m["sha256"]
        for k in ("source_id","class_id","photo_class","query_index"):
            np.testing.assert_array_equal(trial[k],base[k])
        ap = 100*(trial["ap_p"][:,0].astype(float)-base["ap_p"][:,0])
        rank, top1, top10 = (100*(src[tag][:,3:]-src["zero"][:,3:])).T
        if mode=="fields_all":
            def full_metrics(name):
                ahead,tied = full[name].astype(float).T[:2]
                pct = 1-(ahead+(tied-1)*.5)/(len(base["photo_class"])-1)
                return np.column_stack((pct,*[np.clip((k-ahead)/tied,0,1) for k in (1,10)]))
            rank,top1,top10 = (100*(full_metrics("fields")-full_metrics("zero"))).T
        x = np.column_stack((ap,rank,top1,top10))
        g = np.zeros((25,4))
        np.add.at(g,labels,x)
        g /= np.bincount(labels)[:,None]
        cases = np.column_stack(((ap<0)&(rank>0),(ap<0)&(top10>0),(ap>0)&(rank<0)))
        mask = np.column_stack(((g[:,0]<0)&(g[:,1]>0),(g[:,0]<0)&(g[:,3]>0)))
        stats = dict(tag=mode,means=x.mean(0).tolist(),interval=ci(cluster(x,labels)).tolist(),
                     cls=mask.sum(0).tolist(),count=cases.sum(0).tolist(),share=cases.mean(0).tolist(),
                     share_ci=ci(cluster(cases.astype(float),labels)).tolist(),
                     rows=[[m["classes"][i], int(np.sum(labels==i)), *g[i].tolist()] for i in range(25)])
        print(mode,stats["cls"],stats["count"],np.round(stats["share_ci"][0],5))
        by_name.append(stats)
    return by_name


def render(rows):
    target = DIR.parent
    with (target/"source-by-class.csv").open("w",newline="",encoding="utf8") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["trial","class","n","delta_ap","delta_source_percentile_pp",
                    "delta_source_hit1_pp","delta_source_hit10_pp"])
        for group in rows:
            for name,n,*v in group["rows"]:
                w.writerow([group["tag"],name,n,*[f"{x:.7f}" for x in v]])
    html = (DIR.parents[3]/"experiments/ext1_visual_error_audit/source.html.in").read_text("utf-8")
    page = html.replace("__DATA__", json.dumps(rows,ensure_ascii=False).replace("</","<\\/"))
    assert "__DATA__" not in page and len(rows)==5
    (target/"source.html").write_text(page,encoding="utf8",newline="\n")


if __name__=="__main__":
    render(summarize())
