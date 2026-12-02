"""Official retrieval diagnostics, isolated from the baseline evaluator module."""
from pathlib import Path
import json,time,torch
from diagnostics import per_query_metrics
P=Path('/kaggle/working/clip-rank');O=P/'domain-erasure-v1'


def evaluate(split,q,g,ql,gl,sample,outputs,folds,coverage,protocol,start):
    roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
    assert sample['paths']==roles['paths'] and torch.equal(sample['indices'],roles['indices'])
    assert torch.equal(outputs['native'][1],roles['ids'])
    assert float((outputs['native'][2]-roles['weights']).abs().max())<1e-12
    truth=roles['truth'];covered=truth>=0;metric=per_query_metrics();saved={};rows=[]
    for name,(output,ids,weights) in outputs.items():
        ap,pr,mk,pk=metric(output,g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr,ids=ids,weights=weights)
        delta=ap-saved['native']['ap']
        row=dict(condition=name,inductive=name!='disjoint_domain_axis',mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),paired_se=float(delta.std()/len(delta)**.5),top1_covered=float((ids[covered,0]==truth[covered]).float().mean()),top8_covered=float((ids[covered]==truth[covered,None]).any(-1).float().mean()))
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,full_benchmark=False,diagnostic_only=True,queries=len(q),gallery=len(g),results=rows,folds=folds,coverage=coverage,protocol=protocol,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,indices=sample['indices'],paths=sample['paths']),O/(split+'-evidence.pt'))
