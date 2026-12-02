"""Factor support selection and posterior weights without promoting another method."""
from pathlib import Path
import json,os,sys,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'text-route-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from diagnostics import per_query_metrics

@torch.inference_mode()
def main(split):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    _,g,ql,gl,_=load_split(split)
    old=torch.load(O/(split+'-evidence.pt'),weights_only=True)
    q=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)['native'].cuda()
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    banks=torch.load(O/'banks.pt',weights_only=True,map_location='cuda')['banks']
    model=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),raw['source'],100.)
    scores=[normalize(q.double(),dim=-1)@normalize(banks[name].double(),dim=-1).T for name in ['native','no_template_value']]
    supports=[s.topk(8,dim=-1).indices for s in scores];outputs={}
    for a in range(2):
        for b in range(2):
            ids=supports[a];weights=(100*scores[b].gather(1,ids)).softmax(-1)
            probabilities=torch.zeros_like(scores[b]).scatter_(1,ids,weights)
            assert float((probabilities.sum(-1)-1).abs().max())<1e-12
            outputs[f'support{a}_weights{b}']=vector_query(model,q,probabilities)
    assert float((outputs['support0_weights0']-model(q)).abs().max())<1e-6
    metric=per_query_metrics();ap={};rows=[]
    for name,output in outputs.items():
        aa,pp,mk,pk=metric(output,g,ql[old['indices']],gl,split);ap[name]=aa
        rows.append(dict(condition=name,mAP=float(aa.mean()),precision=float(pp.mean()),map_k=mk,p_k=pk))
    from mediation_record import record
    record(split,ap,rows,supports,old)

if __name__=='__main__':main(sys.argv[1])
