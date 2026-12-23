"""Evaluate patch-informed sketch-to-text queries on disjoint seen data."""
from pathlib import Path
import json,sys,torch
from torch.nn import functional as F
from torchmetrics.functional.retrieval import retrieval_average_precision
from text_encoder import FrozenTextEncoder
from text_common_refined import TextCommonRefined
from frozen_common_query import FrozenCommonQuery
P=Path('/kaggle/working/clip-rank')

@torch.inference_mode()
def run(dataset):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    encoder=FrozenTextEncoder();words=json.loads((P/'words.json').read_text())
    reference=TextCommonRefined(encoder,words,minimum=30,geometry='joint_4x1x2',
        spectral='spectral_0.25x0.1',target_choice='target_1.0x0.1',fusion='targetfusion_semantic0.1')
    bank=torch.load(P/'public-lexicon.pt',weights_only=True);ids=reference.subset.cpu()
    model=FrozenCommonQuery(reference.source.float(),reference.target,
        bank['source'][ids].cuda(),bank['target'][ids].cuda(),concepts=32,temperature=30)
    root=P/'strict-seen-development-v2'/dataset
    q=torch.load(root/'sketch.pt',weights_only=True);g=torch.load(root/'photo.pt',weights_only=True)
    cache=torch.load(P/'visual-pool'/f'seen-{dataset}.pt',weights_only=True)
    assert cache['paths']==q['paths']
    assert json.loads((root/'complete.json').read_text())['canonical_overlap']==0
    gallery=g['features'].cuda();ql,gl=q['labels'],g['labels']
    features={k:v.cuda() for k,v in cache['features'].items()}
    variants={'cls':features['cls']}
    for role in ['mean','attention']:
        for weight in [0.1,0.5,1.0]:
            variants[f'{role}_{weight}']=F.normalize(features['cls']+weight*features[role],dim=-1)
    out=P/'pool-seen-v1';out.mkdir(exist_ok=True);reports={}
    for name,visual in variants.items():
        query=model(visual)
        alone=torch.cat([model(x[None]) for x in visual[:17]])
        assert torch.allclose(query[:17],alone,atol=1e-6,rtol=1e-6)
        ap=torch.stack([retrieval_average_precision(F.cosine_similarity(row[None],gallery).cpu(),ql[i]==gl) for i,row in enumerate(query)])
        reports[name]=float(torch.stack([ap[ql==c].mean() for c in ql.unique()]).mean())
        print('SEEN_POOL',dataset,name,reports[name],flush=True)
    encoder.verify()
    (out/(dataset+'.json')).write_text(json.dumps(dict(reports=reports,development_only=True),indent=2))

if __name__=='__main__':run(sys.argv[1])
