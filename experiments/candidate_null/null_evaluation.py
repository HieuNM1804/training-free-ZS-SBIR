"""Measure a fixed blank-query counterfactual after all scores are constructed."""
from pathlib import Path
import json,time,torch
from score_metrics import score_metrics
from ablation_protocol import protocol
P=Path('/kaggle/working/clip-rank');O=P/'candidate-null-v1'


def correlation(a,b):
    a=a.double()-a.double().mean();b=b.double()-b.double().mean()
    return float((a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-30))


def evaluate(split,scores,null,old,g,ql,gl,coverage,error,expected,start):
    ql=ql[old['indices']];metric=score_metrics();base=old['results']['native_posterior']
    rows=[dict(condition='native_posterior',mAP=float(base['ap'].mean()),precision=float(base['precision'].mean()),delta_native=0.)]
    saved=dict(native_posterior=base)
    for name in ['candidate_gate','blank_candidate_score','candidate_minus_blank']:
        values=scores if name=='candidate_gate' else null[None].expand_as(scores) if name=='blank_candidate_score' else (scores-null[None])/2
        assert torch.isfinite(values).all() and float(values.abs().max())<1.00001
        ap,pr,mk,pk=metric(values,g,ql,gl,split)
        if name=='candidate_gate':assert torch.equal(ap,old['results'][name]['ap']) and torch.equal(pr,old['results'][name]['precision'])
        saved[name]=dict(ap=ap,precision=pr);delta=ap-base['ap']
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),paired_se=float(delta.std()/1024**.5))
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    matches=ql[:,None]==gl[None]
    pos=(scores*matches).sum(0)/matches.sum(0).clamp_min(1)
    neg=(scores*(~matches)).sum(0)/(~matches).sum(0).clamp_min(1)
    stats=dict(blank_mean=float(null.mean()),blank_std=float(null.std()),blank_min=float(null.min()),blank_max=float(null.max()),false_score_correlation=correlation(null,neg),positive_score_correlation=correlation(null,pos),mean_positive=float(scores[matches].mean()),mean_negative=float(scores[~matches].mean()))
    report=dict(split=split,queries=1024,gallery=len(g),full_benchmark=False,diagnostic_only=True,inductive=True,results=rows,null_diagnostic=stats,coverage=coverage,protocol=protocol(),photo_cache_error=error,parameter_sha256=expected,raw_replay_exact=True,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,null_scores=null.clone(),indices=old['indices'],paths=old['paths']),O/(split+'-evidence.pt'))
