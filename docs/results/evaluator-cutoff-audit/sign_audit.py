from pathlib import Path
import json,sys,torch
p=Path('/kaggle/working/clip-rank')
sys.path.insert(0,str(p));sys.path.insert(0,str(p/'contour-occupancy'))
import data
from kd_eval import _retrieval_metrics
@torch.inference_mode()
def audit():
 torch.set_num_threads(1);unit=torch.tensor([[1.,0.]])
 def ordered(n,positive):
  v=torch.linspace(.75,.15 if positive else -.75,n)
  return torch.stack((v,(1-v.square()).sqrt()),1)
 result={'synthetic':[],'real':{}}
 for name,ids in [('tail_only',list(range(400,500))),('head_and_tail',list(range(10))+list(range(400,500)))]:
  labels=torch.zeros(600,dtype=torch.long);labels[ids]=1
  a,pa,_,_=_retrieval_metrics(unit,ordered(600,False),torch.tensor([1]),labels,'sketchy_1')
  b,pb,_,_=_retrieval_metrics(unit,ordered(600,True),torch.tensor([1]),labels,'sketchy_1')
  result['synthetic'].append(dict(case=name,signed_ap=float(a),positive_ap=float(b),signed_p=float(pa),positive_p=float(pb)))
 for split in ('sketchy_1','sketchy_2'):
  classes=json.loads((p/'sketchy/classes.json').read_text())[split]
  _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
  t=torch.load(p/'drawing.pt',weights_only=True).float();u=torch.load(p/'photo.pt',weights_only=True).float()
  ix=torch.randperm(len(q),generator=torch.Generator().manual_seed(42))[:48]
  scores=(100*q[ix]@t.T).softmax(2).mean(1)@(100*g@u.T).softmax(1).T
  ranks=scores.argsort(1,descending=True);rows=[]
  for i,rank in enumerate(ranks):
   a,pa,_,_=_retrieval_metrics(unit,ordered(len(g),False),ql[ix[i]][None],gl[rank],split)
   b,pb,_,_=_retrieval_metrics(unit,ordered(len(g),True),ql[ix[i]][None],gl[rank],split)
   rows.append([float(a),float(b),float(pa),float(pb)])
  z=torch.tensor(rows)
  result['real'][split]={'indices':ix.tolist(),'rows_signed_positive':rows,'signed_mAP':float(z[:,0].mean()*100),'positive_mAP':float(z[:,1].mean()*100),'max_AP_difference':float((z[:,0]-z[:,1]).abs().max()),'nonpositive_raw_dot_scores':int((scores<=0).sum())}
 (p/'evaluator-sign-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
audit()