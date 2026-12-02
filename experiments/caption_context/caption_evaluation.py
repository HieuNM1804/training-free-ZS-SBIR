"""Official metrics and label-aware diagnostics after public-context inference."""
from pathlib import Path
import json,time,torch
from diagnostics import per_query_metrics
from ablation_protocol import protocol
P=Path('/kaggle/working/clip-rank');O=P/'caption-context-v1'


def evaluate(split,outputs,g,ql,gl,sample,evidence,coverage,start):
    roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
    assert sample['paths']==roles['paths'] and torch.equal(evidence['native_ids'],roles['ids'])
    truth=roles['truth'];covered=truth>=0;mask=evidence['support'];ids=evidence['selected_ids'];weights=evidence['selected_weights']
    retained=mask[covered,truth[covered]]
    statistics=dict(fallback_count=int(evidence['fallback'].sum()),mean_support=float(evidence['support_counts'].float().mean()),
        covered_truth_retention=float(retained.float().mean()),covered_top1=float((ids[covered,0]==truth[covered]).float().mean()),
        covered_top8=float(((ids[covered]==truth[covered,None])&(weights[covered]>0)).any(-1).float().mean()))
    metric=per_query_metrics();saved={};rows=[]
    for name,query in outputs.items():
        ap,pr,mk,pk=metric(query,g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr)
        delta=ap-saved['native']['ap']
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),paired_se=float(delta.std()/1024**.5))
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,queries=1024,gallery=len(g),full_benchmark=False,diagnostic_only=True,inductive=True,
        results=rows,selection=statistics,native_reconstruction_error=evidence['native_reconstruction_error'],
        coverage=coverage,protocol=protocol(),construction=json.loads((O/'construction.json').read_text()),seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,indices=sample['indices'],paths=sample['paths'],selection=evidence),O/(split+'-evidence.pt'))
