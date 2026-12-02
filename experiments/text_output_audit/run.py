"""Diagnostic selection/output factorial; oracle conditions are not inference methods."""
from pathlib import Path
import json,os,re,sys,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'text-output-audit-v1';B=P/'baseline-k8-sum-branch/package'
sys.path[:0]=[str(B),str(P/'text-mmr-source'),str(P/'vocabulary-geometry-source')]
os.environ['SBIR_DATA_ROOT']=str(P)
from predict import load_model
from original_data import load_split
from diagnostics import per_query_metrics
from text_encoder import FrozenTextEncoder
from ablation_protocol import protocol

@torch.inference_mode()
def main(split):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    official=protocol();q,g,ql,gl,coverage=load_split(split);method=load_model('cuda')
    reference=next(r for r in json.loads((B/'reference-results.json').read_text()) if r['split']==split)
    assert (len(q),len(g))==(reference['queries'],reference['gallery'])
    words=json.loads((B/'words.json').read_text());classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    encoder=FrozenTextEncoder();raw=encoder.encode(['a photo of a '+w+'.' for w in words]).double();encoder.verify()
    canonical=lambda s:re.sub('[^a-z0-9]','',s.lower())
    lookup={canonical(w):i for i,w in enumerate(words)}
    label_word=torch.tensor([lookup.get(canonical(c),-1) for c in classes],device='cuda')
    correct=label_word[ql.cuda()];covered=correct>=0
    x=normalize(q.double(),dim=-1)
    x=normalize(x-(x@method.domain)@method.domain.T,dim=-1)
    x=normalize(x-(x@method.common)@method.common.T,dim=-1)
    x=normalize((x@method.input_basis)*method.input_scale,dim=-1)
    ids=(x@method.atoms.T).topk(8,dim=-1).indices
    transported=(x@method.rotation_left)@method.rotation_right
    metric=per_query_metrics();rows=[];saved={}
    for selection in ['predicted_top8','label_oracle']:
        indices=ids if selection=='predicted_top8' else torch.where(covered[:,None],correct.clamp_min(0)[:,None].expand(-1,8),ids)
        for output in ['baseline_geometry','raw_text']:
            bank=method.target if output=='baseline_geometry' else raw
            parts=[]
            for start in range(0,len(q),128):parts.append(bank[indices[start:start+128]].sum(1))
            z=0.9*torch.cat(parts)+0.1*transported
            if output=='baseline_geometry':z=((z@method.output_basis)*method.output_scale)@method.output_basis.T
            query=normalize(normalize(z,dim=-1),dim=-1).float()
            if selection=='predicted_top8' and output=='baseline_geometry':assert torch.allclose(query,method(q),atol=2e-6,rtol=2e-6)
            ap,pr,mk,pk=metric(query,g,ql,gl,split);key=selection+'-'+output;saved[key]=ap
            if selection=='predicted_top8' and output=='baseline_geometry':
                assert abs(float(ap.mean())-reference['mAP'])<2e-6
                assert abs(float(pr.mean())-reference['precision'])<2e-6
            rows.append(dict(selection=selection,output=output,mAP=float(ap.mean()),precision=float(pr.mean()),
                covered_mAP=float(ap[covered.cpu()].mean()),map_k=mk,p_k=pk))
            print('AUDIT',split,rows[-1],flush=True)
    report=dict(split=split,queries=len(q),gallery=len(g),covered_queries=int(covered.sum()),covered_classes=int((label_word>=0).sum()),
        results=rows,full_benchmark=True,diagnostic_only=True,oracle_not_deployable=True,labels_used_for_analysis_only=True,
        inference_configuration_modified=False,training=False,gradients=False,coverage=coverage,protocol=official)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2));torch.save(saved,O/(split+'-ap.pt'))
if __name__=='__main__':main(sys.argv[1])
