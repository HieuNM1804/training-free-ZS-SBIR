"""Select sketch depth on disjoint seen classes, then use canonical full metrics."""
from pathlib import Path
import json,sys,torch
from torch.nn.functional import cosine_similarity
from torchmetrics.functional.retrieval import retrieval_average_precision
from text_encoder import FrozenTextEncoder
from text_fusion import TextFusion
from original_data import load_split,_retrieval_metrics
from text_top1_run import protocol
P=Path('/kaggle/working/clip-rank')

@torch.inference_mode()
def run(scope,dataset):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    encoder=FrozenTextEncoder();words=json.loads((P/'words.json').read_text())
    def choice(family):
        r=json.loads((P/(family+'-seen-v1')/'selection.json').read_text())
        assert r['unseen_metrics_used'] is False
        return r['selected']
    model=TextFusion(encoder,words,geometry=choice('joint'),spectral=choice('spectral'))
    fusion=choice('fusion')
    cache=torch.load(P/'visual-depth'/f'{scope}-{dataset}.pt',weights_only=True)
    if scope=='seen':
        root=P/'strict-seen-development-v2'/dataset
        q=torch.load(root/'sketch.pt',weights_only=True);g=torch.load(root/'photo.pt',weights_only=True)
        gallery=g['features'].cuda();ql,gl=q['labels'],g['labels'];reports={}
        assert cache['paths']==q['paths']
        for depth,features in cache['features'].items():
            query=model.variants(features.cuda())[fusion]
            ap=torch.stack([retrieval_average_precision(cosine_similarity(row[None],gallery).cpu(),ql[i]==gl) for i,row in enumerate(query)])
            reports[depth]=float(torch.stack([ap[ql==c].mean() for c in ql.unique()]).mean())
            print('DEPTH',dataset,depth,reports[depth],flush=True)
        out=P/'depth-seen-v1';out.mkdir(exist_ok=True)
        result=dict(reports=reports,dataset=dataset,development_only=True)
    else:
        depth=choice('depth');_,gallery,ql,gl,coverage=load_split(dataset)
        features=cache['features'][depth].cuda();query=model.variants(features)[fusion]
        alone=torch.cat([model.variants(row[None])[fusion] for row in features[:17]])
        assert torch.allclose(query[:17],alone,atol=1e-6,rtol=1e-6)
        ap,precision,k,p=_retrieval_metrics(query,gallery,ql,gl,dataset)
        out=P/'text-depth-full-v1';out.mkdir(exist_ok=True)
        result=dict(method='depth_'+depth,split=dataset,mAP=float(ap),precision=float(precision),map_k=k,p_k=p,
            queries=len(query),gallery=len(gallery),full_benchmark=True,official_evaluator=True,
            gallery_unchanged=True,gradient=False,training=False,augmentation=False,coverage=coverage,
            protocol_sha256=protocol(),query_batch_independent=True)
    encoder.verify();(out/(dataset+'.json')).write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':run(sys.argv[1],sys.argv[2])
