from pathlib import Path
import sys,json,hashlib,inspect,torch,torchmetrics
p=Path('/kaggle/working/clip-rank')
sys.path.insert(0,str(p));sys.path.insert(0,str(p/'contour-occupancy'))
from kd_eval import _retrieval_metrics
from data import load
from torchmetrics.functional.retrieval import retrieval_average_precision
@torch.inference_mode()
def audit():
 torch.set_num_threads(1)
 n=600;v=torch.linspace(.75,-.75,n);features=torch.stack((v,(1-v.square()).sqrt()),1);unit=torch.tensor([[1.,0.]])
 rows=[]
 for label,indices in [('tail_positives',list(range(10))+list(range(200,500))),('all_positive',list(range(600))),('no_head_positive',list(range(200,500))),('alternating',list(range(0,600,2)))]:
  labels=torch.zeros(n,dtype=torch.long);labels[indices]=1
  a,b,_,_=_retrieval_metrics(unit,features,torch.tensor([1]),labels,'sketchy_2')
  c,d,_,_=_retrieval_metrics(unit,features[:200],torch.tensor([1]),labels[:200],'sketchy_2')
  rows.append(dict(case=label,full_ap=float(a),cutoff_ap=float(c),full_p=float(b),cutoff_p=float(d)))
 classes=json.loads((p/'sketchy/classes.json').read_text())['sketchy_2']
 _,ql,q=load('sketch',classes);_,gl,g=load('photo',classes)
 t=torch.load(p/'drawing.pt',weights_only=True).float();u=torch.load(p/'photo.pt',weights_only=True).float()
 ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:48]
 scores=((100*q[ix]@t.T).softmax(2).mean(1)@(100*g@u.T).softmax(1).T)
 ranks=scores.argsort(1,descending=True);v=torch.linspace(.75,-.75,len(g));features=torch.stack((v,(1-v.square()).sqrt()),1)
 differences=[]
 for i,rank in enumerate(ranks):
  a,b,_,_=_retrieval_metrics(unit,features,ql[ix[i]][None],gl[rank],'sketchy_2')
  c,d,_,_=_retrieval_metrics(unit,features[:200],ql[ix[i]][None],gl[rank[:200]],'sketchy_2')
  differences.append([float(a-c),float(b-d)])
 source=inspect.getsource(retrieval_average_precision)
 report=dict(torchmetrics_version=torchmetrics.__version__,function_source=source,source_sha256=hashlib.sha256(source.encode()).hexdigest(),synthetic=rows,real_query_ids=ix.tolist(),real_max_difference=torch.tensor(differences).abs().amax(0).tolist(),no_gradients=torch.is_grad_enabled()==False)
 (p/'evaluator-cutoff-audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
audit()