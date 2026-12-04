import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.functional import cosine_similarity,normalize

HERE=Path(__file__).resolve().parent
ROOT=Path("/kaggle/working/clip-rank")
MODIFIER=ROOT/"noun-modifier-invariance-v1"
sys.path.insert(0,str(MODIFIER))
from make_bank import BASE, SPLITS, load_base, sha
from run_study import reference, source_geometry, save_tensor
from diagnose import exact_head_ids, summarize
from contrast import foil_ids,text_directions
from paired_diagnosis import matched
from kd_scores import score_metrics

FULL=("baseline","reflected","static","angle_static")
PILOT=("sham","unprotected","negative_only")


def official_rank_check(cosine, positive_class, target, split):
    # KD ranks ((cos+1)/2) in float32. Preserve every tie, including those caused by that conversion.
    score=((cosine+1)*.5).clamp(torch.finfo(cosine.dtype).eps,1)
    values,inverse=torch.unique(score,sorted=True,return_inverse=True)
    levels=.25+.5*inverse.float()/max(len(values)-1,1)
    proxy=torch.stack((levels,(1-levels.square()).sqrt()),1)
    unit=torch.tensor([[1.,0.]])
    ap,pr,mk,pk=reference._retrieval_metrics(unit,proxy,positive_class.reshape(1),target,split)
    return float(ap),float(pr)


def assets():
    cfg=json.loads((BASE/"config.json").read_text())
    assert all(sha(BASE/n)==d for n,d in cfg["assets"].items())
    base=load_base("cuda")
    native=normalize(torch.load(BASE/"raw-text-bank.pt",map_location="cuda",weights_only=True)["target"].double(),dim=1)
    assert native.shape==base.target.shape
    projected=((base.target@base.output_basis)*base.output_scale)@base.output_basis.T
    anchors=normalize(base.atoms,dim=-1)
    return base,native,projected,anchors


@torch.inference_mode()
def run(split,base,native,projected,anchors):
    started=time.monotonic()
    sketch,photos,y,target,coverage=reference.load_split(split)
    original=reference.query(base,sketch,k=8,beta=30.)
    u=source_geometry(sketch,base)
    gram=anchors@base.atoms.T
    # These nine choices are a pure function of a single original RGB and the public text bank.
    top9=torch.argsort(normalize(photos.double())@native.T,dim=1,descending=True,stable=True)[:,:9].contiguous()
    old=json.loads((MODIFIER/(split+".json")).read_text())
    f=MODIFIER/(split+"-evidence.pt")
    assert coverage==old["coverage"] and reference.protocol()==old["protocol"] and sha(f)==old["evidence_sha256"]
    previous=torch.load(f,weights_only=True,map_location="cpu")
    assert y.equal(previous["labels"])
    pilot=previous["probe"]
    pset=set(pilot.tolist())
    vfolder=ROOT/"visual-instance-evidence-v1"
    source=vfolder/(split+"-evidence.pt")
    assert sha(source)==json.loads((vfolder/(split+".json")).read_text())["evidence_sha256"]
    audit_ids=torch.load(source,weights_only=True,map_location="cpu")["indices"]
    aset=set(audit_ids.tolist())
    metrics=score_metrics()
    nsk=len(y)
    ap={n:torch.zeros(nsk) for n in FULL}
    precision={n:torch.zeros(nsk) for n in FULL}
    probe_ap={n:torch.full((nsk,),torch.nan) for n in PILOT}
    probe_pr={n:torch.full((nsk,),torch.nan) for n in PILOT}
    official=torch.empty((nsk,2))
    table={k:{} for k in ("text_bracket","same_foil_text_bracket")}
    special={j for j in np.linspace(0,nsk-1,12,dtype=int)}
    example_cols=torch.from_numpy(np.linspace(0,len(photos)-1,47,dtype=np.int64))
    examples={}
    supports=[]
    exposure=torch.zeros((nsk,4),dtype=torch.int64)
    head=previous["head"]
    for start in range(0,nsk,6):
        end=min(start+6,nsk)
        batch=range(start,end)
        need_sham=any(i in pset or i in special for i in batch)
        base_q,ids,variants=text_directions(u[start:end],base.atoms,anchors,gram,projected,need_sham)
        assert (base_q-original[start:end]).abs().max()<2e-7
        index=foil_ids(ids,top9)
        supports.append(ids.cpu())
        segment={n:[] for n in FULL}
        selected=[i for i in batch if i in pset]
        pilot_segment={n:[] for n in PILOT}
        for row,i in enumerate(batch):
            foil=index[row]
            values={"baseline":cosine_similarity(original[i:i+1],photos).cpu()}
            for n in FULL[1:]:
                values[n]=cosine_similarity(variants[n][row,foil],photos).cpu()
            for n in FULL:
                segment[n].append(values[n])
            # The scorer above accesses no target classes, other sketches, other photos, or metrics.
            fc=foil.cpu()
            positive=target.eq(y[i])
            used=fc!=top9[:,0].cpu()
            exposure[i]=torch.tensor([int(used[positive].sum()),int(used[~positive].sum()),
                                      int((fc[positive]==head[i]).sum()),int(positive.sum())])
            if i in pset or i in special:
                extra=dict(sham=cosine_similarity(variants["sham"][row,foil],photos).cpu(),
                           unprotected=cosine_similarity(variants["reflected"][row,top9[:,0]],photos).cpu(),
                           negative_only=-cosine_similarity(native[foil].float(),photos).cpu())
                if i in pset:
                    for n in PILOT:pilot_segment[n].append(extra[n])
                if i in special:
                    examples[i]=dict(photos=example_cols,foil=fc[example_cols],support=ids[row].cpu(),
                                     scores={n:v[example_cols] for n,v in {**values,**extra}.items()})
            if i in aset:
                measured=matched(torch.stack([values[n] for n in FULL]).double().numpy(),positive.numpy(),fc.numpy())
                for k,(count,means) in zip(table,measured):
                    table[k][i]=(count,torch.from_numpy(means))
            official[i]=torch.tensor(official_rank_check(values["reflected"],y[i],target,split))
        for n in FULL:
            a,b,mk,pk=metrics(segment[n],photos,y[start:end],target,split)
            ap[n][start:end]=a
            precision[n][start:end]=b
        assert official[start:end,0].equal(ap["reflected"][start:end]) and official[start:end,1].equal(precision["reflected"][start:end])
        if selected:
            for n in PILOT:
                a,b,_,_=metrics(pilot_segment[n],photos,y[selected],target,split)
                probe_ap[n][selected]=a
                probe_pr[n][selected]=b
        if start%1200==0:
            print("RUN",split,end,nsk,round(time.monotonic()-started,1),flush=True)
    assert ap["baseline"].equal(previous["ap"]["baseline"]) and precision["baseline"].equal(previous["precision"]["baseline"])
    support=torch.cat(supports)
    retained=(support==head[:,None]).any(1)
    summary={}
    for n in FULL:
        delta=ap[n].double()-ap["baseline"].double()
        summary[n]=dict(mAP=float(ap[n].mean()),precision=float(precision[n].mean()),delta=float(delta.mean()),
                        class_CI95=summarize(delta,y)["cluster_CI95"],retained_queries=int(retained.sum()),
                        delta_name_retained=float(delta[retained].mean()),delta_name_missing=float(delta[~retained].mean()))
    diag={}
    stored={}
    for n,entries in table.items():
        count=torch.tensor([entries[j][0] for j in audit_ids.tolist()])
        curve=torch.stack([entries[j][1] for j in audit_ids.tolist()])
        stored[n]=dict(count=count,concordance=curve)
        diag[n]=dict(qualified_queries=int((count>0).sum()),matched_positives=int(count.sum()),
                     concordance={method:summarize(curve[:,j],y[audit_ids]) for j,method in enumerate(FULL)},
                     reflected_minus_static=summarize(curve[:,1]-curve[:,2],y[audit_ids]),
                     reflected_minus_angle_static=summarize(curve[:,1]-curve[:,3],y[audit_ids]))
    primary=ap["reflected"].double()
    record=HERE/(split+"-evidence.pt")
    save_tensor(dict(labels=y,head=head,support=support,ap=ap,precision=precision,original_kd_check=official,examples=examples,
                     pilot=pilot,pilot_ap={n:v[pilot] for n,v in probe_ap.items()},pilot_pr={n:v[pilot] for n,v in probe_pr.items()},
                     audit_ids=audit_ids,diagnosis=stored,exposure=exposure),record)
    result=dict(split=split,queries=nsk,gallery=len(photos),coverage=coverage,protocol=old["protocol"],map_k=mk,p_k=pk,
                full_benchmark=True,inductive=True,training=False,primary="reflected",unseen_splits_previously_inspected=True,
                score="cosine between original RGB and a single source-conditioned contrast of actual baseline text embeddings",
                full=summary,official_rank_equivalent_kd_every_query=True,original_baseline_AP_P_exact=True,
                pilot={**{n:dict(mAP=float(ap[n][pilot].mean()),precision=float(precision[n][pilot].mean())) for n in FULL},
                       **{n:dict(mAP=float(v[pilot].mean()),precision=float(probe_pr[n][pilot].mean())) for n,v in probe_ap.items()}},
                delta_vs_static=summarize(primary-ap["static"].double(),y),
                delta_vs_angle_static=summarize(primary-ap["angle_static"].double(),y),
                conditional=diag,exposure=dict(negatives_per_query_mean=float((len(photos)-exposure[:,3]).double().mean()),
                    protected_positive_rate=float(exposure[:,0].sum()/exposure[:,3].sum()),
                    protected_negative_rate=float(exposure[:,1].sum()/(nsk*len(photos)-exposure[:,3].sum())),
                    true_noun_used_as_foil_on_relevant=float(exposure[:,2].sum()/exposure[:,3].sum())),
                evidence_sha256=sha(record),seconds=time.monotonic()-started)
    f=HERE/(split+".json");tmp=f.with_suffix(".partial")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(f)
    print("COMPLETE",split,summary["reflected"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("splits",nargs="+",choices=SPLITS)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    parts=assets()
    for s in parser.parse_args().splits:
        assert not (HERE/(s+".json")).exists()
        run(s,*parts)
