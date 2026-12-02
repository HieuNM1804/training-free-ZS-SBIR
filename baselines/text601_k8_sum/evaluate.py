"""Evaluate the fixed baseline on existing audited original-image CLIP caches."""
from pathlib import Path
import argparse,json,os,torch
from predict import load_model
HERE=Path(__file__).resolve().parent

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-root',type=Path,required=True)
    parser.add_argument('--split',choices=['sketchy_1','sketchy_2','tuberlin'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();os.environ['SBIR_DATA_ROOT']=str(args.cache_root)
    from original_data import load_split,_retrieval_metrics
    from ablation_protocol import protocol
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    official=protocol();q,g,ql,gl,coverage=load_split(args.split)
    model=load_model('cuda');query=model(q)
    assert torch.allclose(query[:17],torch.cat([model(x[None]) for x in q[:17]]),atol=1e-6,rtol=1e-6)
    ap,pr,mk,pk=_retrieval_metrics(query,g,ql,gl,args.split)
    reference=next(r for r in json.loads((HERE/'reference-results.json').read_text()) if r['split']==args.split)
    assert len(q)==reference['queries'] and len(g)==reference['gallery']
    assert float(ap)==reference['mAP'] and float(pr)==reference['precision']
    result=dict(split=args.split,k=8,beta=None,softmax=False,aggregation='unweighted_sum',
        divide_by_k=False,mAP=float(ap),precision=float(pr),map_k=mk,p_k=pk,
        queries=len(q),gallery=len(g),coverage=coverage,protocol=official,reference_exact=True,
        training=False,gradient=False,wordnet_used=False,sketch_residual_weight=0.0,
        transport_weight=0.1,selected_after_unseen_evaluation=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
