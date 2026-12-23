"""Full replay of the standalone public-word query, with pinned vocabulary."""
from pathlib import Path
import json,hashlib,sys,torch
from text_encoder import FrozenTextEncoder,EXPECTED
from text_common_refined import TextCommonRefined
from frozen_common_query import FrozenCommonQuery
from original_data import load_split,_retrieval_metrics
from text_top1_run import protocol
P=Path('/kaggle/working/clip-rank')

@torch.inference_mode()
def run(split):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    def choice(family):
        x=json.loads((P/(family+'-seen-v1')/'selection.json').read_text())
        assert not x['unseen_metrics_used'];return x['selected']
    count,temp=map(int,choice('commonrefined').split('_')[1].split('x'))
    minimum=int(choice('common').split('_')[1])
    words=json.loads((P/'words.json').read_text());encoder=FrozenTextEncoder()
    reference=TextCommonRefined(encoder,words,minimum=minimum,geometry=choice('joint'),
        spectral=choice('spectral'),target_choice=choice('target'),fusion=choice('targetfusion'))
    bank=torch.load(P/'public-lexicon.pt',weights_only=True);ids=reference.subset.cpu()
    names=[bank['words'][i] for i in ids.tolist()]
    model=FrozenCommonQuery(reference.source.float(),reference.target,
        bank['source'][ids].cuda(),bank['target'][ids].cuda(),concepts=count,temperature=temp)
    q,g,ql,gl,coverage=load_split(split);query=model(q)
    saved=torch.load(P/'text-commonrefined-full-v1'/(split+'-queries.pt'),weights_only=True)['text_queries']
    error=float((query.cpu()-saved).abs().max());assert error<2e-6,error
    alone=torch.cat([model(row[None]) for row in q[:17]])
    assert torch.allclose(query[:17],alone,atol=1e-6,rtol=1e-6)
    assert torch.allclose(query[:17],model(q[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
    ap,precision,k,p=_retrieval_metrics(query,g,ql,gl,split)
    earlier=json.loads((P/'text-commonrefined-full-v1'/(split+'.json')).read_text())
    metric_error=max(abs(float(ap)-earlier['mAP']),abs(float(precision)-earlier['precision']))
    assert metric_error<1e-6,metric_error
    encoder.verify();out=P/'standalone-common-audit-v1';out.mkdir(exist_ok=True)
    encoded=json.dumps(names,ensure_ascii=True).encode()
    (out/'words.json').write_bytes(encoded)
    result=dict(split=split,mAP=float(ap),precision=float(precision),queries=len(q),gallery=len(g),
        query_max_error=error,metric_max_error=metric_error,full_benchmark=True,coverage=coverage,
        vocabulary_sha256=hashlib.sha256(encoded).hexdigest(),vocabulary_size=len(names),minimum=minimum,
        concepts=count,temperature=temp,protocol=protocol(),checkpoint=EXPECTED,
        gallery_input_to_method=False,labels_input_to_method=False,training=False,gradient=False)
    (out/(split+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':run(sys.argv[1])
