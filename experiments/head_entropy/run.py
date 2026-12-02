"""Full comparison of frozen CLS, native patch pooling and SCLIP patch pooling."""
from pathlib import Path
import json,os,sys,time,torch
P=Path('/kaggle/working/clip-rank');O=P/'head-entropy-v2';B=P/'baseline-k8-sum-branch/package'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from predict import load_model
from original_data import load_split,_retrieval_metrics
from ablation_protocol import protocol
from encode import encode

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;official=protocol()
    q,g,ql,gl,coverage=load_split(split)
    config=json.loads((B/'config.json').read_text())
    values,statistics=encode(split,coverage,config['clip_parameter_sha256'])
    cache_error=float((values['native_cls']-q.cpu()).abs().max());assert cache_error<2e-6
    query_model=load_model('cuda');reference=next(r for r in json.loads((B/'reference-results.json').read_text()) if r['split']==split)
    assert (len(q),len(g))==(reference['queries'],reference['gallery'])
    results=[]
    for name,features in values.items():
        features=features.cuda();query=query_model(features)
        assert torch.allclose(query[:17],torch.cat([query_model(row[None]) for row in features[:17]]),atol=1e-6,rtol=1e-6)
        assert torch.allclose(query[:17],query_model(features[:17].flip(0)).flip(0),atol=1e-6,rtol=1e-6)
        ap,pr,mk,pk=_retrieval_metrics(query,g,ql,gl,split)
        if name=='native_cls':
            assert abs(float(ap)-reference['mAP'])<2e-6 and abs(float(pr)-reference['precision'])<2e-6
        row=dict(readout=name,mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk,
            head_statistics=statistics[name].mean(0).tolist() if name in statistics else statistics['all_heads'].mean(0).tolist())
        results.append(row);print('READOUT_RESULT',split,json.dumps(row),flush=True)
    report=dict(split=split,results=results,retained_heads=6,total_heads=12,gate_scale=2.0,statistic_names=['spatial_attention_entropy','ink_concentration_diagnostic_only'],queries=len(q),gallery=len(g),coverage=coverage,
        protocol=official,cache_native_error=cache_error,full_benchmark=True,official_evaluator=True,
        training=False,gradients=False,augmentation=False,wordnet=False,softmax_text_weights=False,
        vocabulary_size=601,k=8,residual=0,query_batch_independent=True,query_order_independent=True,
        gallery_input_to_method=False,labels_input_to_method=False,parameters_fixed_before_evaluation=True,
        checkpoint_parameter_sha256=config['clip_parameter_sha256'],seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(features=values,statistics=statistics),O/(split+'-features.pt'))
    print(json.dumps(report),flush=True)
if __name__=='__main__':main(sys.argv[1])
