"""Audit the directional structure experiment offline using archived query-level measures."""

import re

import numpy as np

from experiments.layernorm_fiber.verify import ROOT, PROTOCOL, SPLITS, paired, read, sha

DIR = ROOT/"docs/results/relation-origin/results"
OLD = ROOT/"docs/results/patch-relation-geometry/results"


def metadata(path):
    info = read(path)
    assert re.fullmatch("[0-9a-f]{40}", info["commit"]) and info["seed"] == 42
    assert info["device"] == "Tesla T4" and info["branch"] == "research/relation-origin"
    for key, value in info["sources"].items():
        if key=="checkpoint":
            assert value=="40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
        else:
            assert value == sha(ROOT/key), key
    if "split" in info:
        s = info["split"]
        base = read(OLD/f"cross-{s}.json")
        for k in ("coverage","classes","photos","queries"):
            assert info[k] == base[k]
        if "bank" in info:
            assert info["bank"] == base["bank"]
        assert (info["queries"],info["photos"]) == PROTOCOL[s]
        if isinstance(info.get("reference"),str):
            stage = "profile" if path.stem.startswith("replay-") else "origins"
            assert sha(DIR/f"{stage}-{s}.json") == info["reference"]
        assert sha(path.with_suffix(".npz")) == info["npz_sha256"]
    return info


def effect(values, labels, scale=100):
    result = paired(np.asarray(values, dtype=float)*scale, labels)
    return np.round([result["mean"], *result["class_ci"], result["positive_classes"]], 5)


def validate_origins(s):
    meta = metadata(DIR/f"origins-{s}.json")
    assert meta["label_diagnostic"]
    with np.load(DIR/f"origins-{s}.npz") as a, np.load(OLD/f"structure-{s}.npz") as b:
        q, src, g = a["class_id"], a["source_id"], a["gallery_class"]
        np.testing.assert_array_equal(g[src],q)
        for k in ("query_index","source_id","class_id"):
            np.testing.assert_array_equal(a[k],b[k])
        original = a["layer08"]
        ref = a["reference"]
        np.testing.assert_allclose(original[:,[0,1,2,3,4,6]], b["joint_single"][:,[0,1,2,3,6,7]], atol=2e-6)
        np.testing.assert_allclose(ref,original[:,:2]-original[:,1:3],atol=1e-6)
        np.testing.assert_allclose(ref.mean(0),meta["reference"],atol=1e-9)
        n = len(q)
        print(s, "margins", ref.mean(0), "pc share", *[v.mean() for v in np.split(a["pc_share"],[n])])
        for name, info in meta["results"].items():
            z = a[name]
            assert z.shape==(n,7) and np.isfinite(z).all()
            assert (z[:,4]>=1).all() and (z[:,4]<=z[:,5]).all() and (z[:,5]<=len(g)).all()
            assert (z[:,4]<11).sum()==info["within"] and (z[:,5]<11).sum()==info["full"]
            np.testing.assert_allclose(z.mean(0,dtype=float),info["means"], atol=1e-8)
        for name, info in meta["decomposition"].items():
            terms = a[name+"_terms"]
            np.testing.assert_allclose(terms.sum(1),ref,atol=1e-6)
            np.testing.assert_allclose(terms.mean(0),info["means"],atol=1e-8)
            print(name, "source %", np.round(100*terms.mean(0)[:,0]/ref.mean(0)[0],2),
                  "direction",effect(terms[:,1,0]-terms[:,2,0],q,1))
            coef = a[name+"_coef"].astype(float)
            np.testing.assert_allclose([np.mean(v**2) for v in np.split(coef,[n])],
                                       meta["results"][name]["squared"],atol=1e-6)
        return q, src, original


def validate_profile(s):
    q,src,deep = validate_origins(s)
    meta = metadata(DIR/f"profile-{s}.json")
    with np.load(DIR/f"profile-{s}.npz") as a:
        np.testing.assert_array_equal(q,a["class_id"])
        np.testing.assert_array_equal(src,a["source_id"])
        np.testing.assert_array_equal(meta["counts"],np.bincount(q))
        for key, info in meta["results"].items():
            ranks, sums = a[key+"_ranks"], a[key+"_sums"]
            assert (ranks[:,1]<11).sum()==info["hits"]
            np.testing.assert_allclose(sums.sum(0)/len(q),info["means"],atol=1e-9)
            for j, k in enumerate([3,4]):
                np.testing.assert_allclose(sums[:,k],np.bincount(q,weights=ranks[:,j]))
                np.testing.assert_allclose(sums[:,k+3],np.bincount(q,weights=(ranks[:,j]<11)))
        for key in ("drawing8_share","drawing8_layer00","drawing8_energy","drawing8_pc1",
                    "drawing8_tail","photo8_share","photo8_layer00"):
            r = a[key+"_ranks"][:,1]
            hits = (r<11).astype(float)
            print(s,key,int(hits.sum()),"vs 8",effect(hits-(deep[:,5]<11),q),
                  "vs reverse", effect(hits-(a[key.replace("drawing8_","photo8_")+"_ranks"][:,1]<11),q),
                  "sources w/hit",(np.bincount(src,weights=hits)>0).sum(),"repeat",(np.bincount(src,weights=hits)>1).sum())
        print("share minus layer 0", effect((a["drawing8_share_ranks"][:,1]<11).astype(float)
                                             -(a["drawing8_layer00_ranks"][:,1]<11),q))
    return q, src


def validate(s):
    q, src = validate_profile(s)
    meta = metadata(DIR/f"direction-{s}.json")
    assert meta["primary"]=="photo_residual" and meta["b1_error"]<2e-6 and meta["replay"]<1e-4
    with np.load(DIR/f"direction-{s}.npz") as a, np.load(OLD/f"cross-{s}.npz") as b, np.load(
            DIR/f"profile-{s}.npz") as c:
        np.testing.assert_array_equal(q,a["class_id"])
        np.testing.assert_array_equal(src,a["source_id"])
        np.testing.assert_array_equal(a["query_index"],b["query_index"])
        for case, old in (("base","local_original"),("deep","local_joint")):
            np.testing.assert_allclose(a[case][:,:2].mean(0,dtype=float),b[old].mean(0,dtype=float),atol=5e-6)
        for case, key in (("sketch_input","drawing8_share"),("photo_input","photo8_share")):
            # The profile and direction GEMMs use 256 and 64 queries respectively.
            x,y = a[case+"_only"][:,4:6],c[key+"_ranks"]
            print("rank replay",s,case,np.count_nonzero(x-y,axis=0),np.abs(x-y).max(0))
            np.testing.assert_array_equal(x<11,y<11)
            # Bound the observed displacement in midranks, including half-ties.
            assert np.abs(x-y).max()<=1.5
        for mode, suffix in (("results",""),("diagnostics","_only")):
            for key, r in meta[mode].items():
                z = a[key+suffix]
                assert len(q)==len(z) and np.isfinite(z).all()
                np.testing.assert_allclose(z.mean(0,dtype=float),r["means"],atol=1e-9)
                assert r["top1"]==(z[:,-2]==1).sum() and r["full"]==(z[:,-2]<11).sum()
                assert r["within"]==(z[:,-3]<11).sum()
                if not suffix:
                    print(s,key,round(100*r["means"][0],5), r["full"], "AP vs base",effect(z[:,0]-a["base"][:,0],q),
                          "hit vs base",effect((z[:,-2]<11).astype(float)-(a["base"][:,-2]<11),q))
        print("asymmetric vs deep",effect(a["sketch_input"][:,0]-a["deep"][:,0],q),
              effect((a["sketch_input"][:,-2]<11).astype(float)-(a["deep"][:,-2]<11),q))
    return {k:[100*v["means"][0], v["full"]] for k,v in meta["results"].items()}


def replay(s):
    info = metadata(DIR/f"replay-{s}.json")
    assert max(info["errors"].values())<5e-4
    with np.load(DIR/f"replay-{s}.npz") as a, np.load(DIR/f"profile-{s}.npz") as b, np.load(
            DIR/f"direction-{s}.npz") as c:
        for key in ("query_index","class_id","source_id"):
            np.testing.assert_array_equal(a[key],b[key])
            np.testing.assert_array_equal(a[key],c[key])
        for tag,r in info["results"].items():
            x = a[tag]
            assert x.shape==(info["queries"],9) and np.isfinite(x).all()
            assert ((x[:,:2]>=0)&(x[:,:2]<=1)).all()
            np.testing.assert_allclose(x[:,:2].mean(0,dtype=float)*100,r["metrics"],atol=1e-8)
            assert (x[:,-2]<11).sum()==r["full"] and (x[:,-3]<11).sum()==r["within"]
        old, new = b["drawing8_layer00_ranks"],a["structure"][:,-3:-1]
        np.testing.assert_array_equal(np.abs(old-new).max(0),info["max_rank_change"])
        np.testing.assert_array_equal((old<11)!=(new<11),np.zeros_like(old,dtype=bool))
        assert info["flips"]==[0,0]
        diff = a["combined"][:,0]-c["base"][:,0]
        gain = (a["combined"][:,-2]<11).astype(float)-(c["base"][:,-2]<11)
        print("replay",s,effect(diff,a["class_id"]),effect(gain,a["class_id"]))
        return diff.mean(),info["results"]["combined"]["metrics"][0],gain.mean()


def audit():
    logs = [metadata(DIR/f"capture-{i}.json") for i in (0,1)]
    assert sum(m["rows"] for m in logs)==52089 and max(max(m["max_error"]) for m in logs)<1e-5
    results = [validate(s) for s in SPLITS[:2]]
    primary, base, reverse = [np.array([r[k] for r in results]) for k in ("photo_residual","base","sketch_residual")]
    transfer = (primary[:,0]>=75).all() and all(primary[:,0].mean()>u[:,0].mean() for u in (base,reverse))
    print("Transfer criterion", transfer and (primary[:,1]>base[:,1]).all())
    different = np.asarray([replay(s) for s in SPLITS[:2]])
    print("Block 0 to 8 criterion", different[:,0].mean()>0 and (different[:,1]>=75).all() and (different[:,2]>0).all())


if __name__=="__main__":
    audit()
