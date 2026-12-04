"""Independently recover noun scores by explicit least-squares residualization."""
import json
import sys
import zipfile

import numpy as np
import torch

from make_bank import HERE, LEXICAL, SPLITS, load_base, public_data, sha

sys.path.insert(0,str(LEXICAL))
from evaluate import reference, source_geometry


def check_scores(split,base,atoms,groups):
    report=json.loads((HERE/(split+".json")).read_text())
    f=HERE/(split+"-evidence.pt")
    choice=HERE/(split+"-actions.pt")
    assert sha(f)==report["evidence_sha256"] and sha(choice)==report["actions_sha256"]
    ev=torch.load(f,map_location="cpu",weights_only=True)
    action=torch.load(choice,map_location="cpu",weights_only=True)
    sketch,gallery,y,gy,coverage=reference.load_split(split)
    assert coverage==report["coverage"] and ev["labels"].equal(y) and report["protocol"]==reference.protocol()
    indices=np.linspace(0,len(y)-1,64,dtype=int)
    u=source_geometry(sketch[indices],base)
    raw=u@base.atoms.T
    scores=raw.clone()
    projected_energy={}
    for c,ids in enumerate(groups):
        if len(ids)<2:
            continue
        head=torch.nn.functional.normalize(base.atoms[c],dim=0)
        differences=atoms[ids[1:]]-atoms[ids[0]]
        tangent=differences-(differences@head)[:,None]*head
        # Moore-Penrose inverse of the unsquared system, avoiding condition-number squaring.
        inverse=torch.linalg.pinv(tangent)
        proj=(u@inverse)@tangent
        rank=int(torch.linalg.matrix_rank(tangent))
        remaining=u-proj
        inner=torch.nn.functional.normalize(remaining)@base.atoms[c]
        correction=(1-(1-(u@head).square())*rank/(u.shape[1]-1)).sqrt()
        scores[:,c]=inner*correction
        projected_energy[c]=float(torch.max(abs(proj@head)))
    values,ids=scores.topk(8)
    saved=action["ids"]["modifier"][indices].cuda()
    assert torch.allclose(scores.gather(1,saved),values,atol=1e-10,rtol=0)
    weight_error=float(((30*values).softmax(1).cpu()-action["weights"]["modifier"][indices]).abs().max())
    assert weight_error<1e-9 and max(projected_energy.values())<1e-9
    original=ev["ap"]["baseline"].double()
    for n,r in report["full"].items():
        a=ev["ap"][n].double()
        b=ev["precision"][n].double()
        assert len(a)==len(b)==len(sketch) and a.isfinite().all() and b.isfinite().all()
        assert abs(float(a.mean())-r["mAP"])<2e-7 and abs(float(b.mean())-r["precision"])<2e-7
        assert abs(float((a-original).mean())-r["delta"])<1e-11
        expected=(action["ids"][n]==ev["head"][:,None]).any(1)[ev["eligible"]]
        assert abs(float(expected.double().mean())-r["exact_head_top8_when_eligible"])<1e-11
    for n,measures in ev["pilot"].items():
        assert abs(float(measures[0].mean())-report["pilot_1024"][n]["mAP"])<1e-8
    bound=float((torch.maximum(ev["ap"]["modifier"].double(),original)-original).mean())
    assert abs(bound-report["label_informed_two_ranking_upper_gain"])<1e-11
    assert report["original_evaluator_full_primary"] and report["full_benchmark"] and report["inductive"]
    geo=ev["diagnosis"]
    summary=report["geometry_diagnostic"]
    same=geo["within"]
    for k in ("modifier","foreign","rotated"):
        for c,n in enumerate(("sketch_within","rgb_within")):
            assert abs(float(same["profiles"][k][:,c].nanmean())-summary["planes"][k][n]["mean"])<1e-11
        if summary["paired_photo"]:
            values=same["profiles"][k][:,2]
            recomputed=(torch.sign(same["total"]-values)+1)/2
            assert abs(float(recomputed.nanmean())-summary["planes"][k]["instance_assignment_after_removal"]["mean"])<1e-11
    return dict(queries=len(sketch),gallery=len(gallery),replayed_sketches=len(indices),
                exact_independent_top8=int((ids==saved).all(1).sum()),
                largest_weight_error=weight_error,max_leakage_to_noun=max(projected_energy.values()),
                official_mAP=report["full"]["modifier"]["mAP"],diagnostic_classes=summary["covered_classes"])


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    names=["geometry.py","make_bank.py","run_study.py","diagnose.py","protocol.md","verify.py","families.json","bank.json"]
    for stage in ("bank","study","audit"):
        fname=stage+"-manifest.json"
        meta=json.loads((HERE/fname).read_text())
        assert all(sha(HERE/n)==d for n,d in meta["sha256"].items())
        names.append(fname)
        if stage!="audit":
            f=stage+"-launch.json"
            names.append(f)
            for job in json.loads((HERE/f).read_text())["jobs"]:
                name=f"{stage}-{job['gpu']}-exit.json"
                assert json.loads((HERE/name).read_text())["exit_code"]==0
                names.extend((name,f"{stage}-{job['gpu']}.log"))
    stats=json.loads((HERE/"bank.json").read_text())
    assert sha(HERE/"modifier-bank.pt")==stats["bank_sha256"] and sha(HERE/"families.json")==stats["families_sha256"]
    _,a=public_data()
    a=a.cuda()
    model=load_base("cuda")
    groups=json.loads((HERE/"families.json").read_text())
    checks={}
    for s in SPLITS:
        checks[s]=check_scores(s,model,a,groups)
        names.extend((s+".json",s+"-actions.pt",s+"-evidence.pt"))
    (HERE/"validation.json").write_text(json.dumps(checks,indent=2))
    names.append("validation.json")
    tmp=HERE/"evidence.partial"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.write(HERE/n,n)
        z.writestr("manifest.json",json.dumps({n:sha(HERE/n) for n in names},indent=2))
    tmp.replace(HERE/"evidence.zip")
    print("VERIFIED",sha(HERE/"evidence.zip"),checks,flush=True)
