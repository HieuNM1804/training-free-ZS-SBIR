"""Evaluate fixed controls and explicitly privileged gate donors."""
from pathlib import Path
import json,time
import torch
from original_data import load_split
from ablation_protocol import protocol
from native_posterior import NativePosterior
from diagnostics import per_query_metrics
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'mlp-gate-v1'


def evaluate(reader,q,photo,white,classes,split,start):
    donors=torch.stack([photo['gate'][photo['labels']==i].mean(0) for i in range(len(classes))]).cuda()
    assert torch.isfinite(donors).all()
    y,z=q['y'].cuda(),q['z'].cuda();labels=q['labels'].cuda()
    features=dict(native=q['native'].cuda())
    gates=dict(half_gate=torch.full_like(z,.5),white_gate=white.expand_as(z),
        matched_photo_gate=donors[labels],mismatched_photo_gate=donors[(labels+1)%len(classes)])
    for name,gate in gates.items():features[name]=reader.project(y,z,gate)
    _,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    assert q['paths']==sample['paths'];ql=ql[sample['indices']]
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    model=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),bank['source'],100.)
    roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
    truth=roles['truth'];covered=truth>=0;metric=per_query_metrics();rows=[];saved={}
    for name,f in features.items():
        output=model(f);ap,pr,mk,pk=metric(output,g,ql,gl,split)
        ids=(torch.nn.functional.normalize(f.double(),dim=-1)@model.source.T).topk(8,dim=-1).indices.cpu()
        if name=='native':assert torch.equal(ids,roles['ids'])
        saved[name]=dict(ap=ap,precision=pr,ids=ids);delta=ap-saved['native']['ap']
        row=dict(condition=name,inductive=name not in ['matched_photo_gate','mismatched_photo_gate'],mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),paired_se=float(delta.std()/len(delta)**.5),top1_covered=float((ids[covered,0]==truth[covered]).float().mean()),top8_covered=float((ids[covered]==truth[covered,None]).any(-1).float().mean()))
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,queries=1024,gallery=len(g),full_benchmark=False,diagnostic_only=True,results=rows,coverage=coverage,protocol=protocol(),reconstruction_error=max(q['reconstruction_error'],photo['reconstruction_error']),seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,indices=sample['indices'],paths=sample['paths'],photo_class_gates=donors.cpu(),white_gate=white.cpu(),features={k:v.cpu() for k,v in features.items()}),O/(split+'-evidence.pt'))
