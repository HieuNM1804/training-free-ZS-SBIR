"""Solve the decision-cell projection independently and reproduce the chosen caption."""
import json
import zipfile

import numpy as np
from scipy.optimize import nnls
import torch
from torch.nn.functional import normalize,cosine_similarity

from attainable import HERE,ROOT,PREV,FULL,prior,reference,sha,source_geometry


@torch.inference_mode()
def verify(split,base):
    rep=json.loads((HERE/(split+".json")).read_text())
    evidence=HERE/(split+"-evidence.pt");geometry=HERE/(split+"-geometry.pt")
    assert sha(evidence)==rep["evidence_sha256"] and sha(geometry)==rep["source_sha256"]
    ev=torch.load(evidence,weights_only=True,map_location="cpu")
    cost=torch.load(geometry,weights_only=True,map_location="cpu")
    sketch,photos,y,gy,coverage=reference.load_split(split)
    assert coverage==rep["coverage"] and y.equal(ev["labels"]) and rep["protocol"]==reference.protocol()
    assert ev["official"][:,0].equal(ev["ap"]["selected_text"]) and ev["official"][:,1].equal(ev["precision"]["selected_text"])
    assert (cost["exact"]>=-1e-12).all() and (cost["exact"]+1e-9>=cost["one_boundary"]).all() and cost["exact"][:,0].abs().max()<1e-10
    singleton=normalize(((base.target@base.output_basis)*base.output_scale)@base.output_basis.T).float()
    a=base.atoms.cpu().numpy()
    errors=[]
    pairs=0
    choice_matches=0
    maxscore=0.
    for index,sample in ev["examples"].items():
        u=source_geometry(sketch[index:index+1],base)
        q=reference.query(base,sketch[index:index+1],k=8,beta=30.)
        support=(u@base.atoms.T).topk(8).indices[0].cpu()
        assert support.equal(cost["support"][index])
        uu=u[0].cpu().numpy()
        angular=[0.]
        for j,c in enumerate(support.tolist()):
            differences=a-a[c]
            mask=np.linalg.norm(differences,axis=1)>1e-10
            normals=np.ascontiguousarray(differences[mask])
            coeff,_=nnls(normals.T,uu,maxiter=10*len(normals))
            closest=uu-coeff@normals
            assert np.max(normals@closest)<1e-8
            angle=np.arctan2(np.linalg.norm(uu-closest),np.linalg.norm(closest))
            err=abs(angle-float(cost["exact"][index,j]))
            errors.append(err);angular.append(angle)
        gallery=photos[sample["photos"]]
        target=torch.cat((q,singleton[support]),0)
        scores=torch.stack([cosine_similarity(t[None],gallery) for t in target]).cpu()
        np.testing.assert_allclose(scores.numpy(),sample["scores"].numpy(),atol=4e-7,rtol=0)
        paths=np.arccos(np.clip(scores.double().numpy(),-1,1))+np.array(angular)[:,None]
        choices=paths.argmin(0)
        official=sample["choice"].numpy()
        assert np.max(paths[official,np.arange(len(choices))]-paths.min(0))<1e-7
        reconstructed=scores.numpy()[official,np.arange(len(choices))]
        maxscore=max(maxscore,float(np.max(abs(reconstructed-sample["primary"].numpy()))))
        assert np.max(abs(np.cos(paths.min(0))-sample["charged"].numpy()))<5e-7
        pairs+=len(choices);choice_matches+=int((choices==official).sum())
    assert max(errors)<1e-8 and maxscore<5e-7
    original=ev["ap"]["baseline"].double()
    for k in FULL:
        vals=ev["ap"][k].double();pr=ev["precision"][k].double()
        assert len(vals)==len(pr)==rep["queries"] and vals.isfinite().all() and pr.isfinite().all()
        assert abs(float(vals.mean())-rep["full"][k]["mAP"])<2e-7
        assert abs(float(pr.mean())-rep["full"][k]["precision"])<2e-7
        assert abs(float((vals-original).mean())-rep["full"][k]["delta"])<1e-11
        assert abs(float(vals[ev["pilot"]].mean())-rep["pilot"][k])<2e-7
    mass=ev["masses"];pairs_total=len(y)*len(photos)
    for j,name in ((3,"changed_vs_free"),(4,"changed_vs_one_boundary"),(6,"changed_vs_gap")):
        assert abs(float(mass[:,j].sum())/pairs_total-rep["selection"][name])<1e-12
    return dict(queries=len(sketch),gallery=len(photos),nnls_projections=len(errors),max_angular_error=max(errors),
                independently_scored_pairs=pairs,exact_choices=choice_matches,max_actual_text_cosine_error=maxscore,
                exact_original_KD_every_query=True,primary_mAP=rep["full"]["selected_text"]["mAP"])


if __name__=="__main__":
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    meta=json.loads((HERE/"study-manifest.json").read_text())
    assert all(sha(HERE/n)==d for n,d in meta["hashes"].items())
    audit=json.loads((HERE/"verify-manifest.json").read_text())
    assert sha(HERE/"verify.py")==audit["sha256"]
    names=[*meta["hashes"],"study-manifest.json","study-launch.json","verify.py","verify-manifest.json"]
    for gpu in range(2):
        n=f"study-{gpu}-exit.json"
        assert json.loads((HERE/n).read_text())["exit_code"]==0
        names.extend((n,f"study-{gpu}.log"))
    base=prior.load_base("cuda");checks={}
    for s in prior.SPLITS:
        checks[s]=verify(s,base)
        names.extend((s+".json",s+"-geometry.pt",s+"-evidence.pt"))
    (HERE/"validation.json").write_text(json.dumps(checks,indent=2))
    names.append("validation.json");tmp=HERE/"evidence.partial"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for n in names:z.write(HERE/n,n)
        z.writestr("manifest.json",json.dumps({n:sha(HERE/n) for n in names},indent=2))
    tmp.replace(HERE/"evidence.zip")
    print("VERIFIED",sha(HERE/"evidence.zip"),{s:v["primary_mAP"] for s,v in checks.items()},flush=True)
