"""Evaluate selected public noun-erasure evidence through the fixed text bridge."""
from pathlib import Path
import hashlib,json,os,sys,time,torch
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'caption-counterfactual-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from native_posterior import NativePosterior
from vector_query import vector_query
from selection import select
from counterfactual_evaluation import evaluate

@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    _,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    old=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),weights_only=True)
    assert old['paths']==sample['paths'];q=old['native'].cuda()
    construction=json.loads((O/'construction.json').read_text())
    assert hashlib.sha256((O/'counterfactual-bank.pt').read_bytes()).hexdigest()==construction['bank_sha256']
    bank=torch.load(O/'counterfactual-bank.pt',weights_only=True,map_location='cuda')
    scores,contexts=select(q,bank)
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    bridge=NativePosterior(torch.load(B/'constants.pt',weights_only=True,map_location='cuda'),raw['source'],100.)
    outputs={};selected={}
    for name,s in scores.items():
        values,ids=s.topk(8,dim=-1);weights=(100*values).softmax(-1)
        probabilities=torch.zeros_like(s).scatter_(1,ids,weights)
        outputs[name]=vector_query(bridge,q,probabilities);selected[name]=ids.cpu()
    error=float((outputs['native']-bridge(q)).abs().max());assert error<1e-6
    evaluate(split,outputs,selected,contexts.cpu(),g,ql[sample['indices']],gl,sample,coverage,construction,error,start)

if __name__=='__main__':main(sys.argv[1])
