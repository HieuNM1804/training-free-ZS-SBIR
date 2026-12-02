"""Official full-gallery metrics after label-independent query construction."""
from pathlib import Path
import json,time,torch
from torch.nn.functional import normalize
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'patch-common-v1'


def evaluate(split,features,paths,errors,expected,start):
    _,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    assert sample['paths']==paths;ql=ql[sample['indices']]
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    bridge=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),raw['source'],100.)
    outputs={k:bridge(v.cuda()) for k,v in features.items()}
    roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
    truth=roles['truth'];covered=truth>=0;metric=per_query_metrics();rows=[];saved={}
    for name,query in outputs.items():
        ap,pr,mk,pk=metric(query,g,ql,gl,split)
        ids=(normalize(features[name].cuda().double(),dim=-1)@bridge.source.T).topk(8,dim=-1).indices.cpu()
        if name=='native':assert torch.equal(ids,roles['ids'])
        saved[name]=dict(ap=ap,precision=pr,ids=ids);delta=ap-saved['native']['ap']
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),paired_se=float(delta.std()/1024**.5),top1_covered=float((ids[covered,0]==truth[covered]).float().mean()),top8_covered=float((ids[covered]==truth[covered,None]).any(-1).float().mean()))
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,queries=1024,gallery=len(g),inductive=True,full_benchmark=False,diagnostic_only=True,results=rows,errors=errors,parameter_sha256=expected,native_cache_exact=True,coverage=coverage,protocol=protocol(),seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,features=features,paths=paths,indices=sample['indices']),O/(split+'-evidence.pt'))
