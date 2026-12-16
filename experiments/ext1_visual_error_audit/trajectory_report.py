"""CPU checks and paired contrasts for the Ext-1 native path."""
import csv
import numpy as np
from experiments.ext1_visual_error_audit.details import load, cluster, ci, DIR


def read(kind, ref):
    a,m = load("distinction-"+kind)
    labels = a["class_id"]
    stats = a["stats"]
    changes = a["parts"]
    assert m["seen"]==0 and m["worst"]<1.e-10
    assert {q["role"]:q["input"] for q in m["inputs"]}==ref["tensors"]
    np.testing.assert_array_equal(a["n"],np.bincount(labels))
    assert len(labels)==14179 and stats.shape==(len(m["stages"]),25,6)
    np.testing.assert_allclose(np.diff(stats[:,:,:4],axis=0),changes.sum(2),atol=1e-9)
    np.testing.assert_allclose(stats[:,:,:3].sum(2),stats[:,:,3],atol=1e-9)
    assert 0<=a["last"][:,:,4:].min() and a["last"][:,:,4:].max()<=1
    if kind=="patch":
        h,_ = load("head-accounting")
        last = a["last"][0]
        np.testing.assert_allclose(h["total"][:,:3],last[:,:3],atol=5e-6,rtol=0)
        full,_ = load("full-source")
        np.testing.assert_allclose(full["zero"][:,4],last[:,3],atol=1e-6,rtol=0)
        q,_ = load("source-discrimination")
        # A different GEMM tile width can swap or tie a nearly identical pair.
        # Check the complete 64-query evaluator separately, without rank tolerance.
        sz = np.bincount(full["photo_class"])[labels]-1
        ranks = full["zero"][:,2]+.5*(full["zero"][:,3]-1)
        for label,values in (("trajectory",last[:,5]), ("within_class",q["zero"][:,3])):
            rank_delta = (1-values)*sz-ranks
            print(label, "vs full grid: changed ranks",sum(abs(rank_delta)>1e-8),
                  "largest",abs(rank_delta).max(),"avg percentile delta",np.mean(rank_delta/sz))
            assert np.max(np.abs(rank_delta))<=1+1e-8
            np.testing.assert_allclose(rank_delta*2,np.rint(rank_delta*2),atol=1e-8,rtol=0)
    # Aggregate by cluster but retain the original query weighting within a sample.
    counts = a["n"]
    draw = np.random.default_rng(42).multinomial(25,np.ones(25)/25,size=5000)
    result = []
    for j,name in enumerate(m["stages"]):
        avg = stats[j].sum(0)/len(labels)
        if j==0:
            result.append([kind,name,*avg,*([0.]*14)])
            continue
        delta = stats[j]-stats[j-1]
        effects = np.column_stack((delta[:,[4,5]],changes[j-1,:,:,1],changes[j-1,:,:,2]))
        boot = draw @ effects/(draw@counts)[:,None]
        vals = effects.sum(0)/len(labels)
        row = [kind,name,*avg,*vals[:2],*ci(boot[:,:2]).flatten(),*vals[2:],*ci(boot[:,2:4]).flatten()]
        result.append(row)
        if j>=19:
            print(kind,name,"margin",np.round(avg[1:3],5),"wins",np.round(avg[4:]*100,3),
                  "delta",np.round(vals[:2]*100,3),"CI",np.round(ci(boot[:,:2]).flatten()*100,3),
                  "parts",np.round(vals[2:4],4))
    return result


def transitions(z):
    a,ma = load("transition-natural")
    b,mb = load("transition-endpoints")
    assert ma["inputs"]==mb["inputs"] and ma["seen"]==mb["seen"]==0
    for k in ("source_id","class_id"):
        np.testing.assert_array_equal(z[k],a[k])
        np.testing.assert_array_equal(z[k],b[k])
    np.testing.assert_allclose(z["ap_p"],a["exit"][:,:2],atol=1e-6,rtol=0)
    full,_ = load("full-source")
    np.testing.assert_array_equal(a["exit"][:,2:6],full["zero"][:,:4])
    def outcome(x):
        ap,p,u,v,i,j,s = x.astype(float).T
        assert (v>=1).all() and (j>=1).all() and (u>=i).all()
        return np.column_stack((ap,p,np.clip((10-u)/v,0,1),np.clip((10-i)/j,0,1)))*100
    x,y,w = [outcome(a[tag]) for tag in ("entry","post_attention","exit")]
    q,g = [outcome(b[tag]) for tag in ("sketch_advanced","photo_advanced")]
    sx,px = ((q-x)+(w-g))/2,((g-x)+(w-q))/2
    np.testing.assert_allclose(sx+px,w-x,rtol=0,atol=1e-10)
    for label,s in (("entry",x),("post_attention",y),("exit",w),("q_only",q),("p_only",g),
                    ("attention",y-x),("mlp",w-y),("net",w-x),("interaction",w+x-q-g),
                    ("sketch",sx),("photo",px)):
        interval = ci(cluster(s,z["class_id"]))
        print(label,s.mean(0).round(4),interval[0].round(4),interval[2].round(4))
        yield [label,*s.mean(0),*interval.flatten()]


def save(name,header,rows):
    with (DIR.parent/(name+".csv")).open("w",encoding="utf8",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(header)
        for row in rows:
            assert len(header)==len(row)
            w.writerow([v if isinstance(v,str) else f"{v:.9f}" for v in row])


if __name__=="__main__":
    z,m = load("zero")
    header = ("kind stage wrong category_gap source_gap cosine category_win source_win "
              "delta_category_win delta_source_win category_low category_high source_low source_high "
              "category_sketch category_photo source_sketch source_photo "
              "cat_sketch_low cat_sketch_high cat_photo_low cat_photo_high").split()
    save("trajectory",header,read("patch",m)+read("cls",m))
    save("last-patch-block",("stage AP P100 source10 same10 AP_low AP_high P_low P_high "
                            "source10_low source10_high same10_low same10_high").split(),transitions(z))
