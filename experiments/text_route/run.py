"""Evaluate fixed source text routing banks with an unchanged RGB gallery."""
from pathlib import Path
import json,os,sys,time,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'text-route-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from diagnostics import per_query_metrics
from ablation_protocol import protocol

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    _,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    old=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
    assert sample['paths']==old['paths'];q=old['native'].cuda();ql=ql[sample['indices']]
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    model=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),raw['source'],100.)
    banks=torch.load(O/'banks.pt',weights_only=True)['banks'];outputs={};selected={}
    for name,bank in banks.items():
        scores=normalize(q.double(),dim=-1)@normalize(bank.cuda().double(),dim=-1).T
        values,ids=scores.topk(8,dim=-1);weights=(100*values).softmax(-1)
        posterior=torch.zeros_like(scores).scatter_(1,ids,weights)
        outputs[name]=vector_query(model,q,posterior);selected[name]=ids.cpu()
    error=float((outputs['native']-model(q)).abs().max());assert error<1e-6
    roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
    assert torch.equal(selected['native'],roles['ids'])
    truth=roles['truth'];covered=truth>=0;metric=per_query_metrics();saved={};rows=[]
    for name,query in outputs.items():
        ap,pr,mk,pk=metric(query,g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr)
        delta=ap-saved['native']['ap'];ids=selected[name]
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),top1_covered=float((ids[covered,0]==truth[covered]).float().mean()),top8_covered=float((ids[covered]==truth[covered,None]).any(-1).float().mean()))
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,queries=1024,gallery=len(g),full_benchmark=False,inductive=True,results=rows,native_error=error,coverage=coverage,protocol=protocol(),seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,ids=selected,indices=sample['indices'],paths=sample['paths']),O/(split+'-evidence.pt'))

if __name__=='__main__':main(sys.argv[1])
