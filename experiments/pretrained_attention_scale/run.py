"""Full official evaluation of fixed bidirectional sketch-text attention."""
from pathlib import Path
import json,os,sys,time,torch
P=Path('/kaggle/working/clip-rank');O=P/'pretrained-attention-scale-v1';B=P/'baseline-k8-sum-branch/package'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from predict import load_model
from original_data import load_split,_retrieval_metrics
from ablation_protocol import protocol
from cross_query import CrossModalQuery
from encode import encode

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;official=protocol()
    q,g,ql,gl,coverage=load_split(split)
    config=json.loads((B/'config.json').read_text())
    values,_=encode(split,coverage,config['clip_parameter_sha256'])
    error=float((values['native_cls']-q.cpu()).abs().max());assert error<2e-6
    baseline=load_model('cuda')(q)
    constants=torch.load(B/'constants.pt',map_location='cuda',weights_only=True)
    checkpoint=torch.jit.load('/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt',map_location='cpu')
    attention_scale=float(checkpoint.logit_scale.exp());del checkpoint
    method=CrossModalQuery(constants,attention_scale)
    global_features=values['native_cls'].cuda();patches=values['patch_tokens'].cuda()
    query,stats=method.encode(global_features,patches)
    singleton=torch.cat([method.encode(global_features[i:i+1],patches[i:i+1])[0] for i in range(17)])
    assert torch.allclose(query[:17],singleton,atol=1e-6,rtol=1e-6)
    reverse=method.encode(global_features[:17].flip(0),patches[:17].flip(0))[0].flip(0)
    assert torch.allclose(query[:17],reverse,atol=1e-6,rtol=1e-6)
    ap0,pr0,mk,pk=_retrieval_metrics(baseline,g,ql,gl,split)
    reference=next(r for r in json.loads((B/'reference-results.json').read_text()) if r['split']==split)
    assert float(ap0)==reference['mAP'] and float(pr0)==reference['precision']
    ap,pr,_,_=_retrieval_metrics(query,g,ql,gl,split)
    result=dict(split=split,mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk,
        baseline_mAP=float(ap0),delta_mAP=float(ap-ap0),queries=len(q),gallery=len(g),
        coverage=coverage,protocol=official,cache_native_error=error,full_benchmark=True,
        official_evaluator=True,control_exact=True,training=False,gradients=False,
        augmentation=False,vocabulary_size=601,k=8,wordnet=False,final_residual=0,
        text_aggregation='unweighted_sum',attention_scale=attention_scale,scale_source='frozen_checkpoint_logit_scale',branch_coefficients=[1,1,1],
        parameters_fixed_before_evaluation=True,query_batch_independent=True,query_order_independent=True,
        gallery_input_to_method=False,labels_input_to_method=False,
        diagnostic_names=['top8_overlap','original_score_std','text_adapted_score_std','visual_adapted_score_std'],
        diagnostic_means=stats.mean(0).cpu().tolist(),seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main(sys.argv[1])
