"""Official retrieval and explicit semantic diagnostics after score construction."""
from pathlib import Path
import json,time,torch
from diagnostics import per_query_metrics
from ablation_protocol import protocol
P=Path('/kaggle/working/clip-rank');O=P/'caption-counterfactual-v1'

def evaluate(split,outputs,selected,contexts,g,ql,gl,sample,coverage,construction,error,start):
    roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
    assert sample['paths']==roles['paths'] and torch.equal(selected['native'],roles['ids'])
    truth=roles['truth'];covered=truth>=0;metric=per_query_metrics();saved={};rows=[]
    for name,query in outputs.items():
        ap,pr,mk,pk=metric(query,g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr)
        delta=ap-saved['native']['ap'];ids=selected[name]
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),paired_se=float(delta.std()/1024**.5),top1_covered=float((ids[covered,0]==truth[covered]).float().mean()),top8_covered=float((ids[covered]==truth[covered,None]).any(-1).float().mean()))
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,queries=1024,gallery=len(g),full_benchmark=False,inductive=True,diagnostic_only=True,results=rows,canonical_context_fraction=float((contexts<601).float().mean()),native_error=error,coverage=coverage,protocol=protocol(),construction=construction,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,ids=selected,contexts=contexts,indices=sample['indices'],paths=sample['paths']),O/(split+'-evidence.pt'))
