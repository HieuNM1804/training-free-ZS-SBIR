"""Measure fixed public-word retrieval utility with diagnostic class labels."""
from pathlib import Path
import json,hashlib,os,sys,time,torch
from torch.nn.functional import normalize,cosine_similarity
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'lexical-utility-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from predict import load_model
from diagnostics import per_query_metrics
from score_metrics import score_metrics
from ablation_protocol import protocol
from utility_report import record

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    q,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    roles=torch.load(P/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
    assert sample['paths']==roles['paths'] and torch.equal(sample['indices'],roles['indices'])
    model=load_model('cuda');target=model.target
    atoms=normalize(((target@model.output_basis)*model.output_scale)@model.output_basis.T,dim=-1).float()
    assert atoms.shape==(601,512) and torch.isfinite(atoms).all()
    scores=torch.stack([cosine_similarity(word[None],g).cpu() for word in atoms])
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    words=json.loads((B/'words.json').read_text());assert len(words)==601
    assert torch.equal(gl.unique(sorted=True),torch.arange(len(classes)))
    direct=per_query_metrics();metric=score_metrics();aps=[];precisions=[]
    for c,name in enumerate(classes):
        labels=torch.full((601,),c,dtype=ql.dtype)
        ap,pr,mk,pk=metric(scores,g,labels,gl,split)
        if c==0:
            ca,cp,_,_=direct(atoms[:8],g,labels[:8],gl,split)
            assert torch.equal(ca,ap[:8]) and torch.equal(cp,pr[:8])
        aps.append(ap);precisions.append(pr)
        print('CLASS_UTILITY',split,c+1,len(classes),flush=True)
    table=torch.stack(aps);precision=torch.stack(precisions)
    metadata=dict(protocol=protocol(),coverage=coverage,elapsed_seconds=time.time()-start,
        constants_sha256=hashlib.sha256((B/'constants.pt').read_bytes()).hexdigest(),
        words_sha256=hashlib.sha256((B/'words.json').read_bytes()).hexdigest(),metric_adapter_exact=True,map_k=mk,p_k=pk)
    record(split,table,precision,ql[sample['indices']],classes,words,roles,metadata)

if __name__=='__main__':main(sys.argv[1])
