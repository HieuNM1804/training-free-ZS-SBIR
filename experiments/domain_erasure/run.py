"""Fixed rank-one interventions on native public-concept scoring."""
from pathlib import Path
import hashlib,json,os,sys,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'domain-erasure-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from predict import load_model
from ablation_protocol import protocol
from selector import score,construct
from erasure_metrics import evaluate


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    assert hashlib.sha256((B/'raw-text-bank.pt').read_bytes()).hexdigest()=='c7ef4b484b47cac539b3127a4f19c7eda3ea48efd7892f4e7e761d43950a0b1e'
    q,g,ql,gl,coverage=load_split(split)
    sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    ix=sample['indices'];q=q[ix];ql=ql[ix]
    raw=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    source=normalize(raw['source'].double(),dim=-1)
    target=normalize(raw['target'].double(),dim=-1)
    origin=P/'domain-origin-v1'
    sketch=torch.load(origin/(split+'-sketch.pt'),weights_only=True)
    photo=torch.load(origin/(split+'-photo.pt'),weights_only=True)
    public=source.mean(0)-target.mean(0)
    whiteblack=(sketch['blank']['native'][0]-sketch['blank']['native'][1]).double().cuda()
    model=load_model('cuda')
    scores=dict(native=score(q,source),public_prompt_axis=score(q,source,public),white_black_axis=score(q,source,whiteblack))
    outputs={k:construct(model,q,v) for k,v in scores.items()}
    from empirical_axis import diagnostic_scores
    scores['disjoint_domain_axis'],folds=diagnostic_scores(q,source,sample['paths'],sketch,photo)
    outputs['disjoint_domain_axis']=construct(model,q,scores['disjoint_domain_axis'])
    evaluate(split,q,g,ql,gl,sample,outputs,folds,coverage,protocol(),start)


if __name__=='__main__':main(sys.argv[1])
