"""Official metrics after every query-conditioned score has been fixed."""
from pathlib import Path
import json,time,torch
from torch.nn.functional import cosine_similarity
from diagnostics import per_query_metrics
from score_metrics import score_metrics
from ablation_protocol import protocol
P=Path('/kaggle/working/clip-rank');O=P/'gallery-gate-v1'


def evaluate(split,outputs,text,g,ql,gl,coverage,q,errors,expected,start):
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    assert q['paths']==sample['paths'];ql=ql[sample['indices']]
    metric=per_query_metrics();adapter=score_metrics()
    ap,pr,mk,pk=metric(text,g,ql,gl,split)
    native_ap=ap;saved=dict(native_posterior=dict(ap=ap,precision=pr))
    direct=torch.stack([cosine_similarity(t[None],g).cpu() for t in text[:8]])
    test=adapter(direct,g,ql[:8],gl,split);assert torch.equal(test[0],ap[:8]) and torch.equal(test[1],pr[:8])
    rows=[dict(condition='native_posterior',mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=0.)]
    for name,values in outputs.items():
        assert torch.isfinite(values).all() and float(values.abs().max())<1.00001
        aa,pp,mk,pk=adapter(values,g,ql,gl,split);delta=aa-native_ap
        saved[name]=dict(ap=aa,precision=pp)
        row=dict(condition=name,mAP=float(aa.mean()),precision=float(pp.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),paired_se=float(delta.std()/1024**.5))
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,queries=1024,gallery=len(g),full_benchmark=False,inductive=True,diagnostic_only=True,results=rows,coverage=coverage,protocol=protocol(),errors=errors,parameter_sha256=expected,official_metric_adapter_exact=True,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,indices=sample['indices'],paths=sample['paths'],score_preview={k:v[:32,:32] for k,v in outputs.items()}),O/(split+'-evidence.pt'))
