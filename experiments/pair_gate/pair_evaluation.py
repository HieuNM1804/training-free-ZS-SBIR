"""Evaluate fixed pair scores with the official metric body."""
from pathlib import Path
import json,time,torch
from torch.nn.functional import cosine_similarity
from diagnostics import per_query_metrics
from score_metrics import score_metrics
from ablation_protocol import protocol
P=Path('/kaggle/working/clip-rank');O=P/'pair-gate-v1'


def evaluate(split,scores,q,bridge,g,ql,gl,coverage,paths,cache_error,check,expected,start):
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    ql=ql[sample['indices']];metric=per_query_metrics();adapter=score_metrics()
    prior=torch.load(P/'mlp-gate-v1'/(split+'-evidence.pt'),weights_only=True)
    assert prior['paths']==sample['paths'] and torch.equal(prior['features']['native'],q['native'].cpu())
    native=bridge(q['native']);white=bridge(prior['features']['white_gate'].cuda())
    ap,pr,mk,pk=metric(native,g,ql,gl,split);saved=dict(native_posterior=dict(ap=ap,precision=pr));native_ap=ap
    direct=torch.stack([cosine_similarity(t[None],g).cpu() for t in native[:8]])
    test=adapter(direct,g,ql[:8],gl,split);assert torch.equal(test[0],ap[:8]) and torch.equal(test[1],pr[:8])
    rows=[dict(condition='native_posterior',mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=0.)]
    assert torch.isfinite(scores).all() and float(scores.abs().max())<1.00001
    for name in ['candidate_gate','white_gate']:
        ap,pr,mk,pk=adapter(scores,g,ql,gl,split) if name=='candidate_gate' else metric(white,g,ql,gl,split)
        delta=ap-native_ap;saved[name]=dict(ap=ap,precision=pr)
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),paired_se=float(delta.std()/1024**.5))
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,queries=1024,gallery=len(g),full_benchmark=False,diagnostic_only=True,inductive=True,results=rows,coverage=coverage,protocol=protocol(),photo_cache_error=cache_error,chunk_error=check,parameter_sha256=expected,official_metric_adapter_exact=True,score_mean=float(scores.mean()),score_row_std_mean=float(scores.std(-1).mean()),seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,indices=sample['indices'],paths=sample['paths'],gallery_paths=paths,score_preview=scores[:32,:32]),O/(split+'-evidence.pt'))
