"""Replay source reflections directly in 512 dimensions and check frozen score outcomes."""
from pathlib import Path
import json
import sys
import zipfile

import numpy as np
import torch
from torch.nn.functional import normalize,cosine_similarity

HERE=Path(__file__).resolve().parent
ROOT=Path("/kaggle/working/clip-rank")
sys.path.insert(0,str(ROOT/"noun-modifier-invariance-v1"))
from make_bank import BASE,SPLITS,load_base,sha
from run_study import reference,source_geometry


def readout(v,base):
    values,ids=(v@base.atoms.T).topk(8)
    weight=(30*values).softmax(1)
    mix=(weight[:,:,None]*base.target[ids]).sum(1)
    return normalize(((mix@base.output_basis)*base.output_scale)@base.output_basis.T),ids,weight


def difference(q,foil):
    d=q-foil
    return torch.where(d.norm(dim=-1,keepdim=True)>1e-9,normalize(d),q)


def explicit(source,base,h_ids):
    q,ids,weights=readout(source,base)
    units=normalize(base.atoms)
    a=normalize((units[ids]*weights[:,:,None]).sum(1))
    h=units[h_ids]
    delta=a-h
    axis=normalize(delta)
    do=(delta.square().sum(1,keepdim=True)>2e-12)
    switched=torch.where(do,source-2*(source*axis).sum(1,keepdim=True)*axis,source)
    norm_error=float((switched.norm(dim=1)-source.norm(dim=1)).abs().max())
    score_swap=float(torch.maximum(((switched*a).sum(1)-(source*h).sum(1)).abs(),((switched*h).sum(1)-(source*a).sum(1)).abs())[do[:,0]].max()) if do.any() else 0.
    matrices=torch.stack((a.expand_as(h),h),dim=1)
    pinv=torch.linalg.pinv(matrices)
    inside=((switched[:,None]@pinv)@matrices).squeeze(1)
    sham=torch.where(1-(a*h).sum(1,keepdim=True).square()>1e-12,2*inside-switched,switched)
    alternate,_,_=readout(switched,base)
    scrambled,_,_=readout(sham,base)
    noun=normalize(((base.target[h_ids]@base.output_basis)*base.output_scale)@base.output_basis.T)
    component=noun-(noun*q).sum(1,keepdim=True)*q
    rho=(q*alternate).sum(1,keepdim=True).clamp(-1,1)
    angular_foil=rho*q+(1-rho.square()).clamp_min(0).sqrt()*normalize(component)
    angular=difference(q,angular_foil)
    angular=torch.where((component.norm(dim=1,keepdim=True)>1e-9)&((q-alternate).norm(dim=1,keepdim=True)>1e-9),angular,q)
    return dict(reflected=difference(q,alternate),sham=difference(q,scrambled),static=difference(q,noun),angle_static=angular),norm_error,score_swap


@torch.inference_mode()
def verify(split,base,native):
    rep=json.loads((HERE/(split+".json")).read_text())
    path=HERE/(split+"-evidence.pt")
    assert sha(path)==rep["evidence_sha256"]
    ev=torch.load(path,map_location="cpu",weights_only=True)
    sketch,photos,y,target,coverage=reference.load_split(split)
    assert coverage==rep["coverage"] and reference.protocol()==rep["protocol"] and y.equal(ev["labels"])
    baseline=ev["ap"]["baseline"].double()
    for n,r in rep["full"].items():
        a=ev["ap"][n].double()
        b=ev["precision"][n].double()
        assert a.isfinite().all() and b.isfinite().all() and len(a)==len(sketch)==rep["queries"]
        assert abs(float(a.mean())-r["mAP"])<2e-7 and abs(float(b.mean())-r["precision"])<2e-7
        assert abs(float((a-baseline).mean())-r["delta"])<1e-11
        kept=(ev["support"]==ev["head"][:,None]).any(1)
        assert abs(float((a-baseline)[kept].mean())-r["delta_name_retained"])<1e-11
    assert ev["ap"]["reflected"].equal(ev["original_kd_check"][:,0]) and ev["precision"]["reflected"].equal(ev["original_kd_check"][:,1])
    max_error={k:0. for k in next(iter(ev["examples"].values()))["scores"]}
    swap_error=0.
    norm_error=0.
    checked=0
    for key,data in ev["examples"].items():
        i=int(key)
        g=photos[data["photos"]]
        u=source_geometry(sketch[i:i+1],base)
        q,ids,_=readout(u,base)
        assert ids[0].cpu().equal(data["support"])
        raw=normalize(g.double())@native.T
        absolute=raw.argmax(1)
        raw[:,ids[0]]=-torch.inf
        foil=raw.argmax(1)
        assert foil.cpu().equal(data["foil"])
        private,e1,e2=explicit(u,base,foil)
        unprotected,_,_=explicit(u,base,absolute)
        candidates=dict(**private,baseline=q,unprotected=unprotected["reflected"],negative_only=-native[foil])
        for n,x in candidates.items():
            score=cosine_similarity(x.float(),g).cpu()
            max_error[n]=max(max_error[n],float((score-data["scores"][n]).abs().max()))
        swap_error=max(swap_error,e2)
        norm_error=max(norm_error,e1)
        checked+=len(g)
    assert max(max_error.values())<3e-5 and max(swap_error,norm_error)<1e-9,(max_error,swap_error,norm_error)
    for name,data in ev["diagnosis"].items():
        mask=data["count"]>0
        tab=rep["conditional"][name]
        assert int(mask.sum())==tab["qualified_queries"] and int(data["count"].sum())==tab["matched_positives"]
        curves=data["concordance"][mask]
        assert (curves[:,0]==.5).all()
        for j,method in enumerate(("baseline","reflected","static","angle_static")):
            assert abs(float(curves[:,j].mean())-tab["concordance"][method]["mean"])<1e-12
    return dict(queries=len(sketch),gallery=len(photos),independent_pairs=checked,largest_pair_score_error=max_error,
                source_cosine_interchange_max_error=swap_error,norm_preservation_max_error=norm_error,
                original_KD_rank_replay_every_query=True,primary_mAP=rep["full"]["reflected"]["mAP"])


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    meta=json.loads((HERE/"study-manifest.json").read_text())
    assert all(sha(HERE/n)==d for n,d in meta["hashes"].items())
    names=[*meta["hashes"],"verify.py","case_readout.py","cases.json","verify-manifest.json","study-manifest.json","study-launch.json"]
    for gpu in range(2):
        x=f"study-{gpu}-exit.json"
        assert json.loads((HERE/x).read_text())["exit_code"]==0
        names.extend((x,f"study-{gpu}.log"))
    audit_manifest=json.loads((HERE/"verify-manifest.json").read_text())
    assert all(sha(HERE/n)==d for n,d in audit_manifest["hashes"].items())
    model=load_base("cuda")
    native=normalize(torch.load(BASE/"raw-text-bank.pt",map_location="cuda",weights_only=True)["target"].double())
    checks={}
    for s in SPLITS:
        checks[s]=verify(s,model,native)
        names.extend((s+".json",s+"-evidence.pt"))
    (HERE/"validation.json").write_text(json.dumps(checks,indent=2))
    names.append("validation.json")
    tmp=HERE/"evidence.partial"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for n in names:z.write(HERE/n,n)
        z.writestr("manifest.json",json.dumps({n:sha(HERE/n) for n in names},indent=2))
    tmp.replace(HERE/"evidence.zip")
    print("VERIFIED",sha(HERE/"evidence.zip"),{s:checks[s]["primary_mAP"] for s in checks},flush=True)
