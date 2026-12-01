import torch
@torch.inference_mode()
def evaluate_concept_table(scores,predicted,ql,gl,split,canonical):
 # Compute every possible predicted-concept/true-class AP; lookup includes every query.
 cut=200 if split=='sketchy_2' else len(gl);pk=200 if split=='sketchy_2' else 100
 rank=scores.argsort(1,descending=True)[:,:cut].cpu();labels=gl[rank]
 C=len(scores);ap_table=torch.empty((C,C));p_table=torch.empty_like(ap_table)
 for cls in range(C):
  hits=(labels==cls).float();ap_table[:,cls]=(hits.cumsum(1)/torch.arange(1,cut+1)*hits).sum(1)/hits.sum(1).clamp_min(1);p_table[:,cls]=hits[:,:pk].mean(1)
 pred=predicted.cpu();ap=ap_table[pred,ql];pr=p_table[pred,ql]
 levels=torch.linspace(.75,-.75,cut);ordered=torch.stack((levels,(1-levels.square()).sqrt()),1);unit=torch.tensor([[1.,0.]]);err=0.
 for cls in pred.unique().tolist():
  i=int((pred==cls).nonzero()[0]);ca,cp,_,_=canonical(unit,ordered,ql[i:i+1],gl[rank[cls]],split)
  err=max(err,abs(float(ca)-float(ap[i])),abs(float(cp)-float(pr[i])))
 assert err<2e-6 and len(ap)==len(ql)
 return ap,pr,{'canonical_max_error':err,'canonical_queries':len(pred.unique()),'evaluation':'all queries, exact repeated-ranking factorization'}
