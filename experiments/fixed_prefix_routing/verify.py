"""Verify the text-only factorial audit and decompose the archived-prompt discrepancy."""

import ast

import numpy as np

from experiments.conditional_spatial_axis.verify import ROOT, read, sha


DIR = ROOT/"docs/results/fixed-prefix-routing/results"
SOURCE = ROOT/"experiments/fixed_prefix_routing"
SHA = "bc3d929d2d8deedeefde31d70b2f3ac44fb15cab"


def plan(filename):
    tree = ast.parse((SOURCE/filename).read_bytes())
    return next(ast.literal_eval(x.value) for x in tree.body if isinstance(x,ast.Assign)
                and isinstance(x.targets[0],ast.Name) and x.targets[0].id=="PLAN")


def check():
    rec = read(DIR/"text.json")
    assert rec["commit"]==SHA and rec["plan"]==plan("study.py")
    assert rec["factors"]==["mass","allocation","value"]
    assert rec["seed"]==42 and rec["device"]=="Tesla T4"
    assert rec["checkpoint_file"]=="40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
    assert rec["checkpoint"]==read(ROOT/"baselines/text601_k8_sum/construction.json")["checkpoint"]
    for k,v in rec["sources"].items():
        assert sha(ROOT/k)==v,k
    ids = read(SOURCE/"tokens.json")
    assert ids["prompts"]==["a drawing of a {}.","a photo of the {}."]
    assert ids["words"]==sha(ROOT/"baselines/text601_k8_sum/words.json")
    assert ids["bpe"]=="924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"
    other = read(SOURCE/"forensic.json")
    assert other["rows"]==601
    assert rec["corners"]==[[i//4,(i//2)%2,i%2] for i in range(8)]
    old = read(DIR/"forensic.json")
    assert old["commit"]=="5bd5265d9f4107e7cbf4b4e1000f1905deac82cf"
    assert old["script"]==sha(SOURCE/"forensics.py")
    assert old["hash"]==sha(ROOT/"baselines/text601_k8_sum/raw-text-bank.pt")
    assert old["comparison"]==sha(SOURCE/"forensic.json") and old["tokens"]==sha(SOURCE/"tokens.json")
    assert old["checkpoint"]==rec["checkpoint_file"]
    for idx,role in enumerate(("source","target")):
        x,y = ids["ids"][idx],other["other"]["indefinite"][idx]
        assert len(x)==len(y)==601
        for j,(a,b) in enumerate(zip(x,y,strict=True)):
            assert a[:5]==[49406,320,(3610,1125)[idx],539,(320,518)[idx]]
            assert a[5:]==b[5:] and a[5:]==ids["ids"][1-idx][j][5:] and a[-1]==49407
            assert b[:5]==y[0][:5]
        for key in ("prescribed","indefinite"):
            row = old["results"][role][key]
            assert row["count_near"]==(601 if key=="indefinite" else 0)
            assert row["nearest_identity"]==601
            print(role,key,"min, mean cosine, max L2",row["min_cos"],row["mean_cos"],row["max_l2"])
    f = DIR/"text.npz"
    assert sha(f)==rec["sha256"]
    with np.load(f) as z:
        for k in z.files:
            assert np.isfinite(z[k]).all()
        assert z["archive"].max()<1e-5 and z["replay"].max()<1e-4 and z["canonical"].max()<1e-4
        assert z["errors"].max()<1e-4 and (z["reference"]<.9999).all()
        assert z["mass"].shape==(12,8,601) and z["mass"].min()>=0 and z["mass"].max()<=1
        np.testing.assert_array_equal(z["end"],[len(x)-1 for x in ids["ids"][0]])
        for i,role in enumerate(("source","target")):
            np.testing.assert_allclose(z["reference"][i].mean(),old["results"][role]["prescribed"]["mean_cos"],atol=1e-6)
            assert old["results"][role]["indefinite"]["max_l2"]<1e-5
        p = z["power"]
        assert p.shape==(12,3,4,601,2)
        np.testing.assert_allclose(p[:,:,0,:,0],p[:,:,0,:,1],atol=1e-10)
        np.testing.assert_allclose(p[:,:,0,:,0],p[:,:,1:,:,1].sum(2),atol=1e-10)
        # Orthogonal decomposition in vocabulary x feature space.
        q = p.mean(3)
        np.testing.assert_allclose(q[:,0],q[:,1]+q[:,2],atol=1e-10)
        ratios = q[:,:,:,1]/q[:,:,:1,0].clip(min=1e-24)
        np.testing.assert_allclose(ratios[-1],rec["shares"])
        a,b,c = ratios[-1,:,1:]
        print("net mean / centered fraction",q[-1,1:,0,0]/q[-1,0,0,0])
        print("mean mass",z["mass"][-1,[0,7]].mean(1))
        print("shares",a,b,c)
        print("depth",np.round(ratios[:,2,1:],4))
        print("canonical replay, factor endpoints, archival max",
              z["canonical"].max(),z["replay"].max(),z["archive"].max())
        print("H1 H2 H3",b[2]>.5,c[0]+c[1]>.5,c[0]>c[1])


if __name__=="__main__":
    check()
